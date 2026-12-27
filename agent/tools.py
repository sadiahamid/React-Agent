"""Tool registry plus the Math tool and API tools (weather, currency)."""
from __future__ import annotations

import ast
import json
import math
import operator
import socket
import urllib.error
import urllib.parse
import urllib.request
from dataclasses import dataclass, field
from typing import Any, Callable


class ToolError(Exception):
    """A tool failed in a way the agent should be able to read and recover from."""


# ----------------------------------------------------------------- registry
@dataclass
class Tool:
    name: str
    description: str
    params: dict[str, str]                      # param name -> description
    func: Callable[..., str]
    required: tuple[str, ...] = ()


class ToolRegistry:
    def __init__(self) -> None:
        self._tools: dict[str, Tool] = {}

    def register(self, tool: Tool) -> Tool:
        self._tools[tool.name] = tool
        return tool

    def names(self) -> list[str]:
        return list(self._tools)

    def describe(self) -> str:
        lines = []
        for t in self._tools.values():
            params = ", ".join(f'"{k}": {v}' for k, v in t.params.items())
            lines.append(f"- {t.name}: {t.description}\n  Action Input: {{{params}}}")
        return "\n".join(lines)

    def schemas(self) -> list[dict[str, Any]]:
        return [
            {
                "name": t.name,
                "description": t.description,
                "params": dict(t.params),
                "required": list(t.required),
            }
            for t in self._tools.values()
        ]

    def run(self, name: str, args: dict[str, Any]) -> str:
        tool = self._tools.get(name)
        if tool is None:
            raise ToolError(
                f"Unknown tool '{name}'. Available tools: {', '.join(self._tools)}."
            )
        missing = [p for p in tool.required if p not in args]
        if missing:
            raise ToolError(f"Missing required argument(s) for '{name}': {', '.join(missing)}.")
        unexpected = [a for a in args if a not in tool.params]
        if unexpected:
            raise ToolError(
                f"Unexpected argument(s) for '{name}': {', '.join(unexpected)}. "
                f"Allowed: {', '.join(tool.params)}."
            )
        try:
            return str(tool.func(**args))
        except ToolError:
            raise
        except Exception as exc:  # never let a tool crash the loop
            raise ToolError(f"{type(exc).__name__}: {exc}") from exc


# --------------------------------------------------------------- math tool
_BIN_OPS = {
    ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
    ast.Div: operator.truediv, ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod, ast.Pow: operator.pow,
}
_UNARY_OPS = {ast.UAdd: operator.pos, ast.USub: operator.neg}
_FUNCS = {
    "sqrt": math.sqrt, "sin": math.sin, "cos": math.cos, "tan": math.tan,
    "log": math.log, "log10": math.log10, "exp": math.exp, "abs": abs,
    "round": round, "min": min, "max": max, "floor": math.floor, "ceil": math.ceil,
}
_CONSTS = {"pi": math.pi, "e": math.e}


def safe_eval(expression: str) -> float | int:
    """Evaluate arithmetic without eval(): only whitelisted AST nodes run."""
    if not isinstance(expression, str) or not expression.strip():
        raise ToolError("Expression must be a non-empty string.")
    if len(expression) > 200:
        raise ToolError("Expression too long (max 200 characters).")
    try:
        tree = ast.parse(expression.strip(), mode="eval")
    except SyntaxError:
        raise ToolError(f"Invalid expression syntax: {expression!r}")

    def ev(node: ast.AST):
        if isinstance(node, ast.Expression):
            return ev(node.body)
        if isinstance(node, ast.Constant) and type(node.value) in (int, float):
            return node.value
        if isinstance(node, ast.BinOp) and type(node.op) in _BIN_OPS:
            left, right = ev(node.left), ev(node.right)
            if isinstance(node.op, ast.Pow) and abs(right) > 1000:
                raise ToolError("Exponent too large (max 1000).")
            try:
                return _BIN_OPS[type(node.op)](left, right)
            except ZeroDivisionError:
                raise ToolError("Division by zero is undefined.")
        if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY_OPS:
            return _UNARY_OPS[type(node.op)](ev(node.operand))
        if isinstance(node, ast.Name) and node.id in _CONSTS:
            return _CONSTS[node.id]
        if (isinstance(node, ast.Call) and isinstance(node.func, ast.Name)
                and node.func.id in _FUNCS and not node.keywords):
            return _FUNCS[node.func.id](*[ev(a) for a in node.args])
        raise ToolError(f"Unsupported element in expression: {ast.dump(node)[:60]}")

    try:
        return ev(tree)
    except ToolError:
        raise
    except (ValueError, OverflowError, TypeError) as exc:
        raise ToolError(f"Math error: {exc}")


def calculator(expression: Any) -> str:
    result = safe_eval(str(expression) if isinstance(expression, (int, float)) and not isinstance(expression, bool) else expression)
    if isinstance(result, float):
        if math.isnan(result) or math.isinf(result):
            raise ToolError("Math error: result is not a finite number.")
        if result.is_integer() and abs(result) < 1e15:
            return str(int(result))
        return format(result, ".10g")
    return str(result)


# ------------------------------------------------------------ HTTP helper
def http_get_json(url: str, params: dict | None = None, timeout: float = 8.0) -> dict:
    """GET a URL and return parsed JSON. All failures become ToolError."""
    if params:
        url = f"{url}?{urllib.parse.urlencode(params)}"
    host = urllib.parse.urlparse(url).netloc
    req = urllib.request.Request(url, headers={"User-Agent": "react-agent/1.0"})
    try:
        with urllib.request.urlopen(req, timeout=timeout) as resp:
            return json.loads(resp.read().decode("utf-8"))
    except urllib.error.HTTPError as exc:
        raise ToolError(f"API error: HTTP {exc.code} from {host}.")
    except (socket.timeout, TimeoutError):
        raise ToolError(f"API timeout after {timeout}s calling {host}.")
    except urllib.error.URLError as exc:
        raise ToolError(f"Network error calling {host}: {exc.reason}.")
    except json.JSONDecodeError:
        raise ToolError(f"API returned invalid JSON from {host}.")


# -------------------------------------------------------------- API tools
def get_weather(city: str) -> str:
    if not isinstance(city, str) or not city.strip():
        raise ToolError("'city' must be a non-empty string.")
    geo = http_get_json(
        "https://geocoding-api.open-meteo.com/v1/search",
        {"name": city.strip(), "count": 1},
    )
    results = geo.get("results") or []
    if not results:
        raise ToolError(f"City '{city}' not found. Try a different spelling or a larger nearby city.")
    place = results[0]
    data = http_get_json(
        "https://api.open-meteo.com/v1/forecast",
        {
            "latitude": place["latitude"], "longitude": place["longitude"],
            "current": "temperature_2m,relative_humidity_2m,wind_speed_10m",
        },
    )
    cur = data.get("current")
    if not cur:
        raise ToolError("Weather API response had no current conditions.")
    label = f"{place.get('name', city)}, {place.get('country', '')}".strip(", ")
    return (
        f"{label}: {cur['temperature_2m']}°C, humidity {cur['relative_humidity_2m']}%, "
        f"wind {cur['wind_speed_10m']} km/h (time: {cur.get('time', 'n/a')})"
    )


def convert_currency(amount: Any = 1, **kwargs: Any) -> str:
    src = kwargs.get("from")
    dst = kwargs.get("to")
    if isinstance(amount, bool):
        raise ToolError(f"'amount' must be a number, got {amount!r}.")
    try:
        amount = float(amount)
    except (TypeError, ValueError):
        raise ToolError(f"'amount' must be a number, got {amount!r}.")
    if not math.isfinite(amount):
        raise ToolError(f"'amount' must be a finite number, got {amount!r}.")
    if amount < 0:
        raise ToolError("'amount' must not be negative.")
    for label, code in (("from", src), ("to", dst)):
        if not isinstance(code, str) or len(code.strip()) != 3 or not code.strip().isalpha():
            raise ToolError(f"'{label}' must be a 3-letter currency code like USD, got {code!r}.")
    src, dst = src.strip().upper(), dst.strip().upper()
    if src == dst:
        return f"{amount:g} {src} = {amount:g} {dst} (rate 1.0)"
    # open.er-api.com is free (no key) and covers 160+ currencies including PKR,
    # whereas Frankfurter v1 only covers ~31 ECB currencies and 404s on PKR.
    rate = None
    date = "n/a"
    errors: list[str] = []
    for url, params in (
        (f"https://open.er-api.com/v6/latest/{urllib.parse.quote(src)}", None),
        ("https://api.frankfurter.dev/v1/latest", {"base": src, "symbols": dst}),
    ):
        try:
            data = http_get_json(url, params)
        except ToolError as exc:
            errors.append(str(exc))
            continue
        if data.get("result") == "error":
            errors.append(f"Unsupported currency code '{src}'.")
            continue
        found = (data.get("rates") or {}).get(dst)
        if found is not None:
            rate = found
            date = data.get("date") or data.get("time_last_update_utc") or "n/a"
            break
    if rate is None:
        detail = f" ({errors[0]})" if errors else ""
        raise ToolError(f"No exchange rate returned for {src}->{dst}. Check the currency codes.{detail}")
    return f"{amount:g} {src} = {amount * rate:.2f} {dst} (rate {rate}, date {date})"


def build_default_registry() -> ToolRegistry:
    reg = ToolRegistry()
    reg.register(Tool(
        name="calculator",
        description="Evaluate a math expression. Supports + - * / // % ** (), sqrt, sin, cos, tan, log, log10, exp, abs, round, min, max, floor, ceil, pi, e.",
        params={"expression": "string, e.g. \"(12 + 8) * 3\""},
        func=calculator, required=("expression",),
    ))
    reg.register(Tool(
        name="weather",
        description="Get the current weather for a city (live data from Open-Meteo).",
        params={"city": "string, e.g. \"Lahore\""},
        func=get_weather, required=("city",),
    ))
    reg.register(Tool(
        name="currency",
        description="Convert an amount between currencies using live exchange rates (Frankfurter API).",
        params={"amount": "number", "from": "3-letter code, e.g. \"USD\"", "to": "3-letter code, e.g. \"PKR\""},
        func=convert_currency, required=("from", "to"),
    ))
    return reg
