"""
ReAct-Style Tool-Using Agent (Library Module)
Extracted from Project 04.01. CLI removed, OLLAMA_URL configurable.
"""

from __future__ import annotations

import ast
import asyncio
import math
import os
import re
import urllib.parse
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import httpx

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

OLLAMA_BASE = os.environ.get("OLLAMA_BASE", "http://localhost:11434")
OLLAMA_MODEL = os.environ.get("OLLAMA_MODEL", "smollm2:360m")
MAX_ITERATIONS = 10
TOOL_TIMEOUT = 10
MEMORY_SIZE = 10
SAMPLE_FILES_DIR = Path(__file__).parent / "sample_files"
RETRY_ATTEMPTS = 3
RETRY_DELAYS = [1, 2, 4]


# ---------------------------------------------------------------------------
# Tool Interface
# ---------------------------------------------------------------------------

@dataclass
class ToolParameter:
    name: str
    description: str
    required: bool = True


class Tool(ABC):
    @property
    @abstractmethod
    def name(self) -> str: ...
    @property
    @abstractmethod
    def description(self) -> str: ...
    @property
    @abstractmethod
    def parameters(self) -> list[ToolParameter]: ...
    @abstractmethod
    async def execute(self, **kwargs: Any) -> str: ...

    def format_for_prompt(self) -> str:
        params = ", ".join(f"{p.name}: {p.description}" for p in self.parameters)
        return f"- {self.name}({params}): {self.description}"


# ---------------------------------------------------------------------------
# Tools
# ---------------------------------------------------------------------------

_SAFE_NODES = (ast.Expression, ast.BinOp, ast.UnaryOp, ast.Constant, ast.Call, ast.Name, ast.Load, ast.Add, ast.Sub, ast.Mult, ast.Div, ast.Pow, ast.FloorDiv, ast.Mod, ast.USub, ast.UAdd)
_MATH_GLOBALS: dict[str, Any] = {"sqrt": math.sqrt, "abs": abs, "round": round, "min": min, "max": max, "pi": math.pi, "e": math.e, "sin": math.sin, "cos": math.cos, "tan": math.tan, "log": math.log, "log10": math.log10, "ceil": math.ceil, "floor": math.floor}

def _validate_ast(node: ast.AST) -> None:
    if not isinstance(node, _SAFE_NODES):
        raise ValueError(f"Unsafe expression: {type(node).__name__}")
    for child in ast.iter_child_nodes(node):
        _validate_ast(child)

def safe_math_eval(expr: str) -> float | int:
    expr = expr.replace("^", "**")
    tree = ast.parse(expr, mode="eval")
    _validate_ast(tree)
    return eval(compile(tree, "<math>", "eval"), {"__builtins__": {}}, _MATH_GLOBALS)


class CalculatorTool(Tool):
    @property
    def name(self) -> str: return "calculator"
    @property
    def description(self) -> str: return "Evaluate a math expression."
    @property
    def parameters(self) -> list[ToolParameter]: return [ToolParameter("expression", "Math expression")]
    async def execute(self, **kwargs: Any) -> str:
        expr = kwargs.get("expression", "")
        if not expr: return "Error: No expression"
        try: return str(safe_math_eval(expr))
        except ZeroDivisionError: return "Error: Division by zero"
        except Exception as e: return f"Error: {e}"


class FileReaderTool(Tool):
    @property
    def name(self) -> str: return "file_reader"
    @property
    def description(self) -> str: return "Read a file from sample_files/."
    @property
    def parameters(self) -> list[ToolParameter]: return [ToolParameter("filename", "File name")]
    async def execute(self, **kwargs: Any) -> str:
        filename = kwargs.get("filename", "")
        if not filename: return "Error: No filename"
        try:
            target = (SAMPLE_FILES_DIR / filename).resolve()
            if not str(target).startswith(str(SAMPLE_FILES_DIR.resolve())):
                return "Error: Access denied"
            if not target.is_file():
                available = [f.name for f in SAMPLE_FILES_DIR.resolve().iterdir() if f.is_file()]
                return f"Error: '{filename}' not found. Available: {', '.join(available)}"
            return target.read_text(encoding="utf-8")
        except Exception as e: return f"Error: {e}"


class WebSearchTool(Tool):
    @property
    def name(self) -> str: return "web_search"
    @property
    def description(self) -> str: return "Search DuckDuckGo."
    @property
    def parameters(self) -> list[ToolParameter]: return [ToolParameter("query", "Search query")]
    async def execute(self, **kwargs: Any) -> str:
        query = kwargs.get("query", "")
        if not query: return "Error: No query"
        url = f"https://html.duckduckgo.com/html/?q={urllib.parse.quote_plus(query)}"
        try:
            async with httpx.AsyncClient(timeout=TOOL_TIMEOUT, follow_redirects=True) as client:
                resp = await client.get(url, headers={"User-Agent": "Mozilla/5.0"})
                resp.raise_for_status()
            results = []
            for match in re.finditer(r'<a[^>]*class="result__a"[^>]*>(.*?)</a>', resp.text, re.DOTALL):
                title = re.sub(r"<[^>]+>", "", match.group(1)).strip()
                if title: results.append(title)
            return "\n".join(f"{i+1}. {t}" for i, t in enumerate(results[:5])) or "No results found."
        except Exception as e: return f"Error: {e}"


def create_tool_registry() -> dict[str, Tool]:
    tools = [CalculatorTool(), FileReaderTool(), WebSearchTool()]
    return {t.name: t for t in tools}


# ---------------------------------------------------------------------------
# Retry + Execution
# ---------------------------------------------------------------------------

async def execute_tool_with_retry(tool: Tool, kwargs: dict[str, Any]) -> str:
    for attempt in range(RETRY_ATTEMPTS):
        try:
            return await asyncio.wait_for(tool.execute(**kwargs), timeout=TOOL_TIMEOUT)
        except (asyncio.TimeoutError, Exception) as e:
            if attempt < RETRY_ATTEMPTS - 1:
                await asyncio.sleep(RETRY_DELAYS[min(attempt, len(RETRY_DELAYS) - 1)])
            last_error = str(e)
    return f"Error: {last_error} (after {RETRY_ATTEMPTS} attempts)"


# ---------------------------------------------------------------------------
# Parsing
# ---------------------------------------------------------------------------

@dataclass
class ParsedAction:
    tool_name: str
    argument: str

def parse_actions(text: str) -> list[ParsedAction]:
    actions = []
    for match in re.finditer(r"Action:\s*(\w+)\((.+?)\)\s*$", text, re.MULTILINE):
        arg = match.group(2).strip().strip("\"'")
        actions.append(ParsedAction(match.group(1).strip(), arg))
    return actions

def extract_answer(text: str) -> str | None:
    match = re.search(r"Answer:\s*(.+)", text, re.DOTALL)
    return match.group(1).strip() if match else None

def extract_thought(text: str) -> str | None:
    match = re.search(r"Thought:\s*(.+?)(?=\n(?:Action:|Answer:)|$)", text, re.DOTALL)
    return match.group(1).strip() if match else None


# ---------------------------------------------------------------------------
# Ollama Client
# ---------------------------------------------------------------------------

async def call_ollama(prompt: str, model: str = OLLAMA_MODEL) -> str:
    payload = {"model": model, "prompt": prompt, "stream": False, "options": {"temperature": 0.1, "num_predict": 512}}
    async with httpx.AsyncClient(timeout=60) as client:
        resp = await client.post(f"{OLLAMA_BASE}/api/generate", json=payload)
        resp.raise_for_status()
        return resp.json().get("response", "").strip()


# ---------------------------------------------------------------------------
# Agent
# ---------------------------------------------------------------------------

SYSTEM_PROMPT_TEMPLATE = """\
You are a helpful assistant that can use tools.

Available tools:
{tool_descriptions}

Format:
Thought: <reasoning>
Action: <tool_name>(<argument>)

When done:
Thought: I have the answer.
Answer: <final answer>
"""

@dataclass
class AgentResult:
    answer: str
    thought_trace: list[str] = field(default_factory=list)
    iterations: int = 0


class ReActAgent:
    def __init__(self, tools: dict[str, Tool] | None = None, model: str = OLLAMA_MODEL, max_iterations: int = MAX_ITERATIONS):
        self.tools = tools or create_tool_registry()
        self.model = model
        self.max_iterations = max_iterations
        self.memory: list[dict[str, str]] = []
        descriptions = "\n".join(t.format_for_prompt() for t in self.tools.values())
        self.system_prompt = SYSTEM_PROMPT_TEMPLATE.format(tool_descriptions=descriptions)

    async def run(self, user_query: str) -> AgentResult:
        react_history = ""
        thought_trace: list[str] = []

        for iteration in range(1, self.max_iterations + 1):
            prompt = f"{self.system_prompt}\n\nUser: {user_query}\n\n{react_history}"
            try:
                llm_output = await call_ollama(prompt, self.model)
            except Exception as e:
                return AgentResult(answer=f"LLM error: {e}", thought_trace=thought_trace, iterations=iteration)

            thought = extract_thought(llm_output)
            if thought:
                thought_trace.append(f"[{iteration}] Thought: {thought}")

            answer = extract_answer(llm_output)
            if answer:
                thought_trace.append(f"[{iteration}] Answer: {answer}")
                return AgentResult(answer=answer, thought_trace=thought_trace, iterations=iteration)

            actions = parse_actions(llm_output)
            if not actions:
                fallback = llm_output.strip()
                if fallback:
                    return AgentResult(answer=fallback, thought_trace=thought_trace, iterations=iteration)
                react_history += "\nThought: I need to use a tool or provide an answer.\n"
                continue

            react_history += llm_output.rstrip() + "\n"

            for action in actions:
                if action.tool_name not in self.tools:
                    obs = f"Tool not found: '{action.tool_name}'"
                else:
                    tool = self.tools[action.tool_name]
                    param_name = tool.parameters[0].name if tool.parameters else "input"
                    obs = await execute_tool_with_retry(tool, {param_name: action.argument})
                react_history += f"Observation [{action.tool_name}]: {obs}\n"
                thought_trace.append(f"[{iteration}] {action.tool_name} -> {obs[:200]}")

        return AgentResult(
            answer="Max iterations reached.\n" + react_history,
            thought_trace=thought_trace, iterations=self.max_iterations,
        )
