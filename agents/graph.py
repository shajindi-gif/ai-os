"""Optimized LangGraph workflow: retrieve → plan → research → deliver → persist."""

from __future__ import annotations

import json
import logging
from typing import Any

from langgraph.graph import END, START, StateGraph
from typing_extensions import TypedDict

from config import settings
from rag.store import format_memories_for_prompt, save_memory, search_memory
from tools import OPENAI_TOOL_SCHEMAS, execute_tool
from utils.openai_client import get_openai_client
from utils.retry import retry_call

logger = logging.getLogger(__name__)


class State(TypedDict):
    task: str
    plan: str
    prefetch: str
    memories: str
    research: str
    result: str


def _chat(
    system: str,
    user: str,
    *,
    tools: list[dict[str, Any]] | None = None,
    tool_loop: bool = False,
) -> str:
    messages: list[dict[str, Any]] = [
        {"role": "system", "content": system},
        {"role": "user", "content": user},
    ]

    iterations = settings.max_tool_iterations if tool_loop else 1
    for _ in range(iterations):
        kwargs: dict[str, Any] = {
            "model": settings.openai_model,
            "messages": messages,
        }
        if tools:
            kwargs["tools"] = tools

        def _call():
            return get_openai_client().chat.completions.create(**kwargs)

        response = retry_call(_call, max_attempts=settings.openai_max_retries, label="chat")
        message = response.choices[0].message

        if not tool_loop or not message.tool_calls:
            return message.content or ""

        messages.append(
            {
                "role": "assistant",
                "content": message.content,
                "tool_calls": [
                    {
                        "id": tc.id,
                        "type": "function",
                        "function": {
                            "name": tc.function.name,
                            "arguments": tc.function.arguments,
                        },
                    }
                    for tc in message.tool_calls
                ],
            }
        )

        for tool_call in message.tool_calls:
            try:
                args = json.loads(tool_call.function.arguments or "{}")
            except json.JSONDecodeError:
                args = {}
            output = execute_tool(tool_call.function.name, args)
            messages.append(
                {
                    "role": "tool",
                    "tool_call_id": tool_call.id,
                    "content": output,
                }
            )

    for msg in reversed(messages):
        if msg.get("role") == "assistant" and msg.get("content"):
            return msg["content"]
    return ""


def retrieve_memories(state: State) -> dict[str, str]:
    parts: list[str] = []
    if state.get("prefetch"):
        parts.append(f"## Pre-fetched Data\n{state['prefetch']}")

    hits = search_memory(state["task"])
    rag_text = format_memories_for_prompt(hits)
    if rag_text != "No relevant memories found.":
        parts.append(f"## Knowledge Base\n{rag_text}")

    return {"memories": "\n\n".join(parts) if parts else "No relevant context."}


def planner(state: State) -> dict[str, str]:
    plan = _chat(
        "You are the AI Company CEO's strategic planner. "
        "Break the task into 3-5 clear, actionable steps. Be concise.",
        f"Task: {state['task']}\n\nContext:\n{state['memories']}",
    )
    return {"plan": plan}


def researcher(state: State) -> dict[str, str]:
    research = _chat(
        "You are a research agent. Gather facts using web search, finance, "
        "and file tools. Focus on data collection, not final conclusions.",
        (
            f"Task: {state['task']}\n"
            f"Plan:\n{state['plan']}\n\n"
            f"Context:\n{state['memories']}"
        ),
        tools=OPENAI_TOOL_SCHEMAS,
        tool_loop=True,
    )
    return {"research": research}


def deliver(state: State) -> dict[str, str]:
    """Merged synthesis + execution — one LLM pass instead of two."""
    output = _chat(
        "You are the CEO's delivery agent. Analyze research, identify insights "
        "and risks, then produce a complete publishable report with actionable "
        "recommendations. Use tools only if you need additional data.",
        (
            f"Task: {state['task']}\n"
            f"Plan:\n{state['plan']}\n\n"
            f"Context:\n{state['memories']}\n\n"
            f"Research:\n{state.get('research', '')}"
        ),
        tools=OPENAI_TOOL_SCHEMAS,
        tool_loop=True,
    )
    return {"result": output}


def persist_result(state: State) -> dict[str, str]:
    try:
        save_memory(
            f"Task: {state['task']}\nResult: {state['result']}",
            metadata={"type": "task_result", "task": state["task"][:200]},
        )
    except Exception as exc:
        logger.warning("Failed to persist memory: %s", exc)
    return {}


def build_ceo_graph():
    workflow = StateGraph(State)

    workflow.add_node("retrieve", retrieve_memories)
    workflow.add_node("planner", planner)
    workflow.add_node("researcher", researcher)
    workflow.add_node("deliver", deliver)
    workflow.add_node("persist", persist_result)

    workflow.add_edge(START, "retrieve")
    workflow.add_edge("retrieve", "planner")
    workflow.add_edge("planner", "researcher")
    workflow.add_edge("researcher", "deliver")
    workflow.add_edge("deliver", "persist")
    workflow.add_edge("persist", END)

    return workflow.compile()


_ceo_app = None


def run_agent(task: str, prefetch: str = "") -> str:
    """Run the optimized LangGraph agent workflow."""
    global _ceo_app
    if _ceo_app is None:
        _ceo_app = build_ceo_graph()

    final = _ceo_app.invoke(
        {
            "task": task,
            "plan": "",
            "prefetch": prefetch,
            "memories": "",
            "research": "",
            "result": "",
        }
    )
    return final["result"]
