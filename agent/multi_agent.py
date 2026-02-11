"""
Multi-Agent Workflow System (Library Module)
Extracted from Project 04.02. CLI/Rich display removed, made importable.
"""

from __future__ import annotations

import asyncio
import os
import time
import uuid
from dataclasses import dataclass, field
from datetime import datetime
from enum import Enum
from html.parser import HTMLParser
from typing import Any, Callable, Coroutine
from urllib.parse import quote_plus

import httpx

# ---------------------------------------------------------------------------
# Configuration
# ---------------------------------------------------------------------------

OLLAMA_BASE = os.environ.get("OLLAMA_BASE", "http://localhost:11434")
OLLAMA_MODEL = os.environ.get("OLLAMA_MODEL", "smollm2:360m")

# ---------------------------------------------------------------------------
# Shared Memory
# ---------------------------------------------------------------------------

class SharedMemory:
    def __init__(self) -> None:
        self._store: dict[str, Any] = {}
    def read(self, key: str) -> Any:
        return self._store.get(key)
    def write(self, key: str, value: Any) -> None:
        self._store[key] = value
    def list_keys(self) -> list[str]:
        return list(self._store.keys())
    def clear(self) -> None:
        self._store.clear()

# ---------------------------------------------------------------------------
# Execution Trace
# ---------------------------------------------------------------------------

@dataclass
class TraceEntry:
    timestamp: str
    agent_name: str
    action: str
    input_summary: str
    output_summary: str
    duration_seconds: float = 0.0

class ExecutionTrace:
    def __init__(self) -> None:
        self.entries: list[TraceEntry] = []
    def log(self, agent_name: str, action: str, input_summary: str, output_summary: str, duration_seconds: float = 0.0) -> None:
        self.entries.append(TraceEntry(
            timestamp=datetime.now().strftime("%H:%M:%S"),
            agent_name=agent_name, action=action,
            input_summary=input_summary[:200], output_summary=output_summary[:200],
            duration_seconds=duration_seconds,
        ))
    def to_dict_list(self) -> list[dict]:
        return [{"timestamp": e.timestamp, "agent": e.agent_name, "action": e.action, "input": e.input_summary, "output": e.output_summary, "duration": e.duration_seconds} for e in self.entries]
    def clear(self) -> None:
        self.entries.clear()

# ---------------------------------------------------------------------------
# Task
# ---------------------------------------------------------------------------

class TaskStatus(str, Enum):
    PENDING = "pending"
    RUNNING = "running"
    COMPLETED = "completed"
    FAILED = "failed"

@dataclass
class Task:
    description: str
    assigned_agent: str
    task_id: str = field(default_factory=lambda: uuid.uuid4().hex[:8])
    dependencies: list[str] = field(default_factory=list)
    output: str = ""
    status: TaskStatus = TaskStatus.PENDING

# ---------------------------------------------------------------------------
# Web Search Tool
# ---------------------------------------------------------------------------

class _DDGHTMLParser(HTMLParser):
    def __init__(self) -> None:
        super().__init__()
        self._results: list[str] = []
        self._capture = False
        self._current = ""
    def handle_starttag(self, tag: str, attrs: list[tuple[str, str | None]]) -> None:
        cls = dict(attrs).get("class", "")
        if tag == "a" and "result__a" in cls:
            self._capture = True; self._current = ""
        if tag == "td" and "result-snippet" in cls:
            self._capture = True; self._current = ""
    def handle_endtag(self, tag: str) -> None:
        if self._capture and tag in ("a", "td"):
            if self._current.strip(): self._results.append(self._current.strip())
            self._capture = False; self._current = ""
    def handle_data(self, data: str) -> None:
        if self._capture: self._current += data
    @property
    def results(self) -> list[str]:
        return self._results

async def web_search(query: str, max_results: int = 5) -> str:
    url = f"https://lite.duckduckgo.com/lite/?q={quote_plus(query)}"
    try:
        async with httpx.AsyncClient(follow_redirects=True, timeout=15) as client:
            resp = await client.get(url, headers={"User-Agent": "Mozilla/5.0"})
            resp.raise_for_status()
            parser = _DDGHTMLParser()
            parser.feed(resp.text)
            results = parser.results[:max_results * 2]
            if not results: return f"No results for: {query}"
            formatted = [f"- {results[i]}: {results[i+1]}" for i in range(0, len(results)-1, 2)]
            return f"Search results for '{query}':\n" + "\n".join(formatted[:max_results])
    except Exception as e:
        return f"Search failed: {e}"

# ---------------------------------------------------------------------------
# Ollama Client
# ---------------------------------------------------------------------------

async def call_ollama(prompt: str, system: str = "", model: str = OLLAMA_MODEL, temperature: float = 0.7) -> str:
    payload: dict[str, Any] = {"model": model, "prompt": prompt, "stream": False, "options": {"temperature": temperature}}
    if system: payload["system"] = system
    async with httpx.AsyncClient(timeout=300) as client:
        resp = await client.post(f"{OLLAMA_BASE}/api/generate", json=payload)
        resp.raise_for_status()
        return resp.json().get("response", "")

# ---------------------------------------------------------------------------
# Agent
# ---------------------------------------------------------------------------

ToolFunc = Callable[[str], Coroutine[Any, Any, str]]

@dataclass
class Agent:
    name: str
    role: str
    system_prompt: str
    tools: list[ToolFunc] = field(default_factory=list)
    model: str = OLLAMA_MODEL

    async def execute(self, task: str, context: str = "", memory: SharedMemory | None = None, trace: ExecutionTrace | None = None) -> str:
        start = time.time()
        tool_results = ""
        if self.tools:
            query_prompt = f"Given this task, generate 1-2 short search queries (one per line):\nTask: {task}"
            queries_raw = await call_ollama(query_prompt, system="Output only search queries.", model=self.model)
            queries = [q.strip().strip("\"'") for q in queries_raw.strip().splitlines() if q.strip()] or [task[:100]]
            parts = []
            for tool_fn in self.tools:
                for query in queries[:2]:
                    if trace: trace.log(self.name, "tool_call", f"search: {query[:80]}", "...", 0)
                    parts.append(await tool_fn(query))
            tool_results = "\n\n".join(parts)

        prompt_parts = []
        if context: prompt_parts.append(f"## Context\n{context}")
        if tool_results: prompt_parts.append(f"## Tool Results\n{tool_results}")
        prompt_parts.append(f"## Task\n{task}\n\nProvide a thorough response.")

        if trace: trace.log(self.name, "llm_call", task[:100], "...", 0)
        result = await call_ollama("\n\n".join(prompt_parts), system=self.system_prompt, model=self.model)
        duration = time.time() - start
        if trace: trace.log(self.name, "completed", task[:100], result[:150], duration)
        return result

# ---------------------------------------------------------------------------
# Orchestrator
# ---------------------------------------------------------------------------

class Orchestrator:
    def __init__(self, model: str = OLLAMA_MODEL, dynamic_spawning: bool = False) -> None:
        self.memory = SharedMemory()
        self.trace = ExecutionTrace()
        self.model = model
        self.dynamic_spawning = dynamic_spawning
        self.agents = self._create_default_agents()

    def _create_default_agents(self) -> dict[str, Agent]:
        return {
            "Researcher": Agent(name="Researcher", role="Research Specialist", system_prompt="You are a research specialist. Gather and organize information. Be thorough.", tools=[web_search], model=self.model),
            "Writer": Agent(name="Writer", role="Professional Writer", system_prompt="You are a professional writer. Create well-structured, engaging content from research.", model=self.model),
            "Critic": Agent(name="Critic", role="Critical Reviewer", system_prompt="You are a critical reviewer. Evaluate for accuracy, clarity, completeness. Score 1-10.", model=self.model),
        }

    def _create_plan(self, user_task: str) -> list[Task]:
        t1 = Task(description=f"Research: {user_task}", assigned_agent="Researcher")
        t2 = Task(description=f"Write draft about: {user_task}", assigned_agent="Writer", dependencies=[t1.task_id])
        t3 = Task(description=f"Review draft about: {user_task}", assigned_agent="Critic", dependencies=[t2.task_id])
        t4 = Task(description=f"Revise draft incorporating feedback about: {user_task}", assigned_agent="Writer", dependencies=[t3.task_id])
        return [t1, t2, t3, t4]

    async def run(self, user_task: str) -> dict[str, Any]:
        self.memory.clear()
        self.trace.clear()
        self.trace.log("Orchestrator", "start", user_task[:100], "Creating plan", 0)

        plan = self._create_plan(user_task)
        completed_tasks: dict[str, Task] = {}

        for task in plan:
            for dep_id in task.dependencies:
                if dep_id not in completed_tasks:
                    task.status = TaskStatus.FAILED
                    task.output = f"Missing dependency: {dep_id}"
                    continue

            agent = self.agents.get(task.assigned_agent)
            if not agent:
                task.status = TaskStatus.FAILED
                task.output = f"Unknown agent: {task.assigned_agent}"
                completed_tasks[task.task_id] = task
                continue

            task.status = TaskStatus.RUNNING
            context_parts = []
            for key in ["research_findings", "draft", "critique"]:
                val = self.memory.read(key)
                if val: context_parts.append(f"{key}:\n{val}")
            context = "\n\n---\n\n".join(context_parts)

            try:
                result = await agent.execute(task=task.description, context=context, memory=self.memory, trace=self.trace)
                task.output = result
                task.status = TaskStatus.COMPLETED
                if task.assigned_agent == "Researcher": self.memory.write("research_findings", result)
                elif task.assigned_agent == "Writer": self.memory.write("draft", result)
                elif task.assigned_agent == "Critic": self.memory.write("critique", result)
            except Exception as e:
                task.status = TaskStatus.FAILED
                task.output = f"Error: {e}"
                self.trace.log(agent.name, "error", task.description[:80], str(e)[:150], 0)

            completed_tasks[task.task_id] = task

        final_output = self.memory.read("draft") or "No output produced."
        return {
            "output": final_output,
            "trace": self.trace.to_dict_list(),
            "memory_keys": self.memory.list_keys(),
            "tasks_completed": sum(1 for t in completed_tasks.values() if t.status == TaskStatus.COMPLETED),
            "tasks_total": len(plan),
        }
