import operator
import os
import subprocess
import sys
from dataclasses import dataclass, field
from typing import Annotated

import tyro
from langchain_core.messages import HumanMessage, ToolMessage
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.tools import tool
from langchain_openrouter import ChatOpenRouter
from langgraph.graph import END, START, StateGraph

DEFAULT_MODEL = "qwen/qwen3.6-plus:free"


def get_models() -> list[str]:
    return [
        DEFAULT_MODEL,
        "anthropic/claude-3.5-sonnet",
        "openai/gpt-4o",
        "google/gemini-2.0-flash-001",
        "deepseek/deepseek-chat",
    ]


@dataclass
class Args:
    """CLI arguments for agentic-coding."""

    prompt: str | None = None
    model: str | None = None
    api_key: str | None = None
    list_models: bool = False


@dataclass
class State:
    messages: Annotated[list, operator.add] = field(default_factory=list)
    approved: bool = field(default=False)


@tool
def run_subprocess(command: str) -> str:
    """Runs a subshell command."""
    try:
        result = subprocess.run(command, shell=True, capture_output=True, text=True)
        return result.stdout + result.stderr
    except Exception as e:
        return str(e)


def build_graph(llm):
    tools = [run_subprocess]
    prompt = ChatPromptTemplate.from_messages(
        [
            (
                "system",
                "You are a helpful AI assistant. Think step by step. Use tools when necessary.",
            ),
            MessagesPlaceholder("messages"),
        ]
    )
    agent = prompt | llm.bind_tools(tools)

    def call_agent(state):
        response = agent.invoke(state.messages)
        return {"messages": [response]}

    def permission_node(state):
        last_msg = state.messages[-1]
        commands = [
            tc["args"]["command"] for tc in last_msg.tool_calls if tc["name"] == "run_subprocess"
        ]
        if not commands:
            return {}
        print("Proposed commands:")
        for i, cmd in enumerate(commands, 1):
            print(f"{i}. {cmd}")
        while True:
            perm = input("Approve? (Y/N): ").strip().upper()
            if perm in ["Y", "N"]:
                break
            print("Please enter Y or N.")
        if perm == "Y":
            return {"approved": True}
        else:
            return {
                "approved": False,
                "messages": [
                    HumanMessage(
                        content="Permission denied for the proposed commands. Please propose an alternative or continue without."
                    )
                ],
            }

    def execute_node(state):
        last_msg = state.messages[-1]
        tool_calls = last_msg.tool_calls
        messages = []
        for tc in tool_calls:
            if tc["name"] == "run_subprocess":
                cmd = tc["args"]["command"]
                try:
                    result = subprocess.run(cmd, shell=True, capture_output=True, text=True)
                    out = result.stdout + result.stderr
                except Exception as e:
                    out = str(e)
                print(f"Output of '{cmd}':\n{out}")
                messages.append(ToolMessage(content=out, tool_call_id=tc["id"], name=tc["name"]))
        return {"messages": messages, "approved": False}

    def should_continue(state):
        last_msg = state.messages[-1]
        if last_msg.tool_calls:
            return "permission"
        return END

    def permission_conditional(state):
        if state.approved:
            return "execute"
        return "agent"

    graph = StateGraph(State)
    graph.add_node("agent", call_agent)
    graph.add_node("permission", permission_node)
    graph.add_node("execute", execute_node)
    graph.add_edge(START, "agent")
    graph.add_conditional_edges("agent", should_continue, {"permission": "permission", END: END})
    graph.add_conditional_edges(
        "permission", permission_conditional, {"execute": "execute", "agent": "agent"}
    )
    graph.add_edge("execute", "agent")
    return graph.compile()


def main() -> None:
    args = tyro.cli(Args)

    if args.list_models:
        for m in get_models():
            print(m)
        return

    if args.prompt is None:
        print("--prompt is required (or use --list-models)", file=sys.stderr)
        raise SystemExit(1)

    api_key = args.api_key or os.environ.get("OPENROUTER_API_KEY")
    if not api_key:
        print("API key required. Set OPENROUTER_API_KEY or pass --api-key", file=sys.stderr)
        raise SystemExit(1)

    model = args.model or DEFAULT_MODEL

    os.environ["OPENROUTER_API_KEY"] = api_key
    llm = ChatOpenRouter(model=model)

    graph = build_graph(llm)
    inputs = {"messages": [HumanMessage(content=args.prompt)], "approved": False}

    for event in graph.stream(inputs):
        if "agent" in event:
            msg = event["agent"]["messages"][0]
            if msg.content:
                print("AI:", msg.content)


if __name__ == "__main__":
    main()
