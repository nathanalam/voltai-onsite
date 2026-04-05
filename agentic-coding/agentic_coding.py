import os
from typing import Annotated

import tyro
from langchain_core.messages import HumanMessage
from langchain_openrouter import ChatOpenRouter
from langgraph.prebuilt import create_react_agent


def get_models() -> list[str]:
    return ["qwen/qwen3.6-plus:free", "minimax/minimax-m2.7", "deepseek/deepseek-v3.2"]


class Args:
    prompt: Annotated[
        str,
        tyro.conf.Positional,
        tyro.doc("The prompt to send to the agent"),
    ]
    model: Annotated[
        str | None,
        tyro.Option,
        tyro.doc(f"Model to use. Default: {get_models()[0]}"),
    ] = None
    api_key: Annotated[
        str | None,
        tyro.Option,
        tyro.doc("OpenRouter API key (or set OPENROUTER_API_KEY env var)"),
    ] = None
    list_models: Annotated[
        bool,
        tyro.Option,
        tyro.doc("List available models and exit"),
    ] = False


def main() -> None:
    args = tyro.cli(Args)

    if args.list_models:
        for m in get_models():
            print(m)
        return

    api_key = args.api_key or os.environ.get("OPENROUTER_API_KEY")
    if not api_key:
        tyro.fail("API key required. Set OPENROUTER_API_KEY or pass --api-key")

    model = args.model or get_models()[0]

    llm = ChatOpenRouter(
        model=model,
        api_key=api_key,
    )

    agent = create_react_agent(llm, [])

    response = agent.invoke({"messages": [HumanMessage(content=args.prompt)]})
    print(response["messages"][-1].content)


if __name__ == "__main__":
    main()
