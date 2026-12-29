"""The ReAct control loop: Thought -> Action -> Observation, with reflection."""
from __future__ import annotations

import json
import logging
import re
import time
import uuid
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path

from .llm import BaseLLM, LLMError
from .parser import ParseError, parse_output
from .prompts import (FORMAT_REMINDER, REFLECTION_TEMPLATE, VERIFY_TEMPLATE,
                      build_system_prompt)
from .tools import ToolError, ToolRegistry

log = logging.getLogger("react_agent")


@dataclass
class Step:
    n: int                      # sequence number inside the run
    iteration: int              # which loop iteration produced it
    kind: str                   # thought | action | observation | reflection | error | final
    content: str
    tool: str | None = None
    tool_input: dict | None = None
    is_error: bool = False
    timestamp: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())
    elapsed_ms: int = 0

    def to_dict(self) -> dict:
        return asdict(self)


@dataclass
class RunResult:
    run_id: str
    question: str
    answer: str
    status: str                 # success | max_steps | failed | error
    iterations: int
    reflections: int
    duration_ms: int
    steps: list[Step]
    timestamp: str = field(default_factory=lambda: datetime.now(timezone.utc).isoformat())

    def to_dict(self) -> dict:
        d = asdict(self)
        d["steps"] = [s.to_dict() for s in self.steps]
        return d


_PLACEHOLDER_RE = re.compile(
    r"\[(?:observation|result|value|data|answer|temperature|weather|rate|amount|price|city|insert|pending|tbd|placeholder|todo)[^\]]*\]"
    r"|<(?:observation|result|value|data|temperature|weather|rate)[^>]*>",
    re.I,
)
_WEATHER_RE = re.compile(r"\b(weather|temperature|forecast|humidity|wind|raining|sunny|climate)\b", re.I)
_CURRENCY_RE = re.compile(
    r"\b(convert|exchange\s+rate|usd|pkr|eur|gbp|inr|sar|aed|cad|aud|jpy|cny|rupees?|dollars?|euros?|pounds?)\b",
    re.I,
)
_MATH_RE = re.compile(r"\d+\s*[+\-*/^%]\s*\d+|\bsqrt\s*\(|\b(?:divided\s+by|multiplied\s+by|plus|minus|percent\s+of)\b", re.I)
_IMPOSSIBLE_RE = re.compile(r"\b(undefined|division\s+by\s+zero|impossible|cannot|can't|unavailable|failed|error)\b", re.I)


def _check_ungrounded_final(question: str, steps: list[Step], answer: str) -> str | None:
    """Catch obvious placeholder or skipped-tool Final Answers without an extra LLM call."""
    if _PLACEHOLDER_RE.search(answer):
        return (
            "Final Answer contains placeholder text instead of real data. "
            "Call the required tool using Action and Action Input first."
        )
    has_observation = any(s.kind == "observation" for s in steps)
    if not has_observation and not _IMPOSSIBLE_RE.search(answer):
        needed: list[str] = []
        if _WEATHER_RE.search(question):
            needed.append("weather")
        if _CURRENCY_RE.search(question):
            needed.append("currency")
        if _MATH_RE.search(question):
            needed.append("calculator")
        if needed:
            tools_str = " and ".join(needed)
            return (
                f"You gave a Final Answer without calling any tool. "
                f"Call {tools_str} using Action and Action Input to get real data first."
            )
    return None


class ReActAgent:
    def __init__(self, llm: BaseLLM, registry: ToolRegistry, max_steps: int = 8,
                 max_reflections: int = 3, verify_final: bool = False,
                 log_path: str | None = "logs/agent_runs.jsonl") -> None:
        self.llm = llm
        self.registry = registry
        self.max_steps = max_steps
        self.max_reflections = max_reflections
        self.verify_final = verify_final
        self.log_path = log_path

    # ---------------------------------------------------------------- run
    def run(self, question: str) -> RunResult:
        run_id = uuid.uuid4().hex[:8]
        t0 = time.perf_counter()
        steps: list[Step] = []
        scratch: list[str] = []          # the text the LLM sees as history
        failed_actions: set[str] = set() # exact (tool, input) pairs that already failed
        reflections = 0
        system = build_system_prompt(self.registry.describe())

        def add(kind: str, content: str, iteration: int, **kw) -> Step:
            step = Step(n=len(steps) + 1, iteration=iteration, kind=kind, content=content,
                        elapsed_ms=int((time.perf_counter() - t0) * 1000), **kw)
            steps.append(step)
            log.info("[%s] #%d it=%d %s: %s", run_id, step.n, iteration, kind, content[:160])
            return step

        def finish(status: str, answer: str, iterations: int) -> RunResult:
            result = RunResult(run_id, question, answer, status, iterations, reflections,
                               int((time.perf_counter() - t0) * 1000), steps)
            self._write_log(result)
            return result

        def reflect(problem: str, iteration: int) -> bool:
            """Write a reflection into the history. Returns False if the budget is spent."""
            nonlocal reflections
            if reflections >= self.max_reflections:
                return False
            reflections += 1
            prompt = REFLECTION_TEMPLATE.format(
                question=question, scratchpad="\n".join(scratch) or "(empty)", problem=problem)
            try:
                text = self.llm.generate(system, prompt).strip()
                text = text.removeprefix("Reflection:").strip()[:600]
            except LLMError:
                text = ""
            if not text:
                text = f"{problem} I will fix this and try a different, corrected approach."
            add("reflection", text, iteration)
            scratch.append(f"Reflection: {text}")
            return True

        def give_up(iteration: int) -> RunResult:
            msg = f"Stopped after {self.max_reflections} reflections without recovering."
            add("error", msg, iteration, is_error=True)
            return finish("failed", msg, iteration)

        for it in range(1, self.max_steps + 1):
            prompt = f"Question: {question}\n\n" + "\n".join(scratch) + "\n\nContinue with your next step."
            try:
                raw = self.llm.generate(system, prompt, stop=["Observation:"])
            except LLMError as exc:
                add("error", f"LLM call failed: {exc}", it, is_error=True)
                return finish("error", f"LLM error: {exc}", it)

            # ---- parse
            try:
                parsed = parse_output(raw)
            except ParseError as exc:
                add("error", f"Parse error: {exc}\nRaw output: {raw.strip()[:400]}", it, is_error=True)
                scratch.append(f"(invalid reply: {raw.strip()[:200]})\nObservation: {FORMAT_REMINDER}")
                if not reflect(f"Output format error: {exc}", it):
                    return give_up(it)
                continue

            if parsed.thought:
                add("thought", parsed.thought, it)

            # ---- final answer
            if parsed.final_answer is not None:
                answer = parsed.final_answer
                guard_issue = _check_ungrounded_final(question, steps, answer)
                if guard_issue:
                    add("error", f"Guard rejected the answer: {guard_issue}", it, is_error=True)
                    scratch.append(
                        f"Thought: {parsed.thought}\nFinal Answer (rejected): {answer}\n"
                        f"Observation: Rejected: {guard_issue}"
                    )
                    if not reflect(guard_issue, it):
                        return give_up(it)
                    continue
                if self.verify_final:
                    critique = self._verify(system, question, scratch, answer)
                    if critique:
                        add("error", f"Verifier rejected the answer: {critique}", it, is_error=True)
                        scratch.append(f"Thought: {parsed.thought}\nFinal Answer (rejected): {answer}\n"
                                       f"Observation: Rejected by verifier: {critique}")
                        if not reflect(f"Final answer rejected: {critique}", it):
                            return give_up(it)
                        continue
                add("final", answer, it)
                return finish("success", answer, it)

            # ---- action
            tool, args = parsed.action, parsed.action_input or {}
            add("action", f"{tool}({json.dumps(args, ensure_ascii=False)})", it,
                tool=tool, tool_input=args)
            scratch.append(f"Thought: {parsed.thought}\nAction: {tool}\n"
                           f"Action Input: {json.dumps(args, ensure_ascii=False)}")

            signature = f"{tool}:{json.dumps(args, sort_keys=True)}"
            try:
                if signature in failed_actions:
                    raise ToolError("You already tried this exact action and it failed. "
                                    "Change the tool or its input instead of repeating it.")
                observation = self.registry.run(tool, args)
            except ToolError as exc:
                failed_actions.add(signature)
                add("observation", f"Error: {exc}", it, tool=tool, is_error=True)
                scratch.append(f"Observation: Error: {exc}")
                if not reflect(f"Tool '{tool}' failed with: {exc}", it):
                    return give_up(it)
                continue

            add("observation", observation, it, tool=tool)
            scratch.append(f"Observation: {observation}")

        msg = f"Reached the maximum of {self.max_steps} steps without a final answer."
        add("error", msg, self.max_steps, is_error=True)
        return finish("max_steps", msg, self.max_steps)

    # ------------------------------------------------------------ helpers
    def _verify(self, system: str, question: str, scratch: list[str], answer: str) -> str | None:
        """Ask the LLM to check the answer. Returns a critique, or None if it looks OK."""
        prompt = VERIFY_TEMPLATE.format(
            question=question, scratchpad="\n".join(scratch) or "(no tool calls)", answer=answer)
        try:
            verdict = self.llm.generate(system, prompt).strip()
        except LLMError:
            return None
        if verdict.upper().startswith("WRONG"):
            return verdict.split(":", 1)[-1].strip() or "Answer judged incorrect."
        return None

    def _write_log(self, result: RunResult) -> None:
        if not self.log_path:
            return
        try:
            path = Path(self.log_path)
            path.parent.mkdir(parents=True, exist_ok=True)
            with path.open("a", encoding="utf-8") as fh:
                fh.write(json.dumps(result.to_dict(), ensure_ascii=False) + "\n")
        except OSError as exc:
            log.warning("Could not write run log: %s", exc)
