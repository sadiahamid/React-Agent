"""Parser for the Thought / Action / Action Input / Final Answer format."""
from __future__ import annotations

import json
import re
from dataclasses import dataclass


class ParseError(Exception):
    """The model output does not follow the ReAct format."""


@dataclass
class ParsedOutput:
    thought: str
    action: str | None = None
    action_input: dict | None = None
    final_answer: str | None = None


_THOUGHT = re.compile(
    r"Thought\s*:\s*(.*?)(?=(?:\n|(?<=[.!?]))\s*Action\s*:|Final Answer\s*:|\Z)", re.S | re.I
)
_ACTION = re.compile(r"(?:^|(?<=[.!?]))\s*Action\s*:\s*([^\n]+)", re.M | re.I)
_ACTION_INPUT = re.compile(r"Action Input\s*:\s*(.*)", re.S | re.I)
_FINAL = re.compile(r"Final Answer\s*:\s*(.*)", re.S | re.I)


def _clean_name(name: str) -> str:
    return name.strip().strip("`'\"*").strip()


def _strip_fences(text: str) -> str:
    text = text.strip()
    if text.startswith("```"):
        text = re.sub(r"^```[a-zA-Z]*\s*", "", text)
        text = re.sub(r"```.*$", "", text, flags=re.S)
    return text.strip()


def parse_output(text: str) -> ParsedOutput:
    """Turn raw LLM text into a ParsedOutput or raise ParseError.

    Anything after a hallucinated 'Observation:' is discarded, because only
    the real tool is allowed to write observations.
    """
    if not text or not text.strip():
        raise ParseError("Empty response.")
    text = re.split(r"\n\s*Observation\s*:", text, maxsplit=1)[0].strip()

    thought_m = _THOUGHT.search(text)
    thought = thought_m.group(1).strip() if thought_m else ""
    action_m = _ACTION.search(text)
    final_m = _FINAL.search(text)

    if action_m and (not final_m or action_m.start() < final_m.start()):
        name = _clean_name(action_m.group(1))
        if not name:
            raise ParseError("'Action:' is empty. Provide a tool name.")
        input_m = _ACTION_INPUT.search(text, action_m.end())
        if not input_m:
            raise ParseError(
                "Found 'Action:' but no 'Action Input:'. "
                'Action Input must be a JSON object, e.g. {"expression": "2+2"}.'
            )
        raw = _strip_fences(input_m.group(1))
        try:
            value, _ = json.JSONDecoder().raw_decode(raw)
        except json.JSONDecodeError as exc:
            raise ParseError(f"Action Input is not valid JSON ({exc.msg}). Got: {raw[:120]!r}")
        if not isinstance(value, dict):
            raise ParseError("Action Input must be a JSON object (key/value pairs).")
        return ParsedOutput(thought=thought, action=name, action_input=value)

    if final_m:
        answer = final_m.group(1).strip()
        if not answer:
            raise ParseError("'Final Answer:' is empty.")
        return ParsedOutput(thought=thought, final_answer=answer)

    raise ParseError("Output contains neither 'Action:' nor 'Final Answer:'.")
