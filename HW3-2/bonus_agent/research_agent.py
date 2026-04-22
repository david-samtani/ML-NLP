"""
Research Agent (Bonus Part 4)

LangGraph ReAct agent that answers open-ended research questions by searching
Wikipedia, reading targeted sections, and taking notes before synthesizing a
final answer. Same pattern as src/agents/tool_calling_agent_langchain.py.
"""
import os

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.tools import StructuredTool
from langchain_openai import ChatOpenAI
from langgraph.prebuilt import create_react_agent

from bonus_agent.tools import (
    get_page_sections,
    get_wikipedia_summary,
    read_wikipedia_page,
    read_wikipedia_section,
    reset_notes,
    search_wikipedia,
    take_note,
    view_notes,
)

SYSTEM_PROMPT = """You are a careful research assistant. You answer the user's
questions by looking up facts on Wikipedia, not from your own memory. Your goal
is accuracy with citations.

Workflow:
1. Call search_wikipedia to find candidate articles.
2. Call get_wikipedia_summary to confirm the article is relevant.
3. For long articles, call get_page_sections and then read_wikipedia_section
   on the 1-2 sections that matter. Only use read_wikipedia_page for short
   articles.
4. Call take_note every time you find a fact that answers part of the question.
   Each note must include the source article title.
5. When you have enough information, call view_notes, then reply to the user
   in plain prose, citing article titles inline.

Rules:
- Do not answer from memory. If Wikipedia has no information, say so.
- If the user asks a follow-up, reuse existing notes before searching again.
- Keep answers concise (2-5 sentences for simple questions, up to a short
  paragraph for complex ones) and always cite the article title.
"""


def _wrap(fn) -> StructuredTool:
    return StructuredTool.from_function(
        func=fn, name=fn.__name__, description=fn.__doc__ or ""
    )


def build_agent(model: str = "gpt-4o-mini", temperature: float = 0.0):
    tools = [
        _wrap(search_wikipedia),
        _wrap(get_wikipedia_summary),
        _wrap(get_page_sections),
        _wrap(read_wikipedia_section),
        _wrap(read_wikipedia_page),
        _wrap(take_note),
        _wrap(view_notes),
    ]
    llm = ChatOpenAI(model=model, temperature=temperature)
    return create_react_agent(llm, tools=tools)


class ResearchAgent:
    """Stateful wrapper: one instance = one conversation. Call respond(user_msg)
    each turn. Use this when plugging into arksim."""

    def __init__(self, model: str = "gpt-4o-mini", temperature: float = 0.0):
        reset_notes()
        self.graph = build_agent(model=model, temperature=temperature)
        self.messages = [SystemMessage(content=SYSTEM_PROMPT)]

    def respond(self, user_msg: str) -> str:
        self.messages.append(HumanMessage(content=user_msg))
        result = self.graph.invoke(
            {"messages": self.messages},
            config={"recursion_limit": 40},
        )
        self.messages = result["messages"]
        return self.messages[-1].content


def run_cli() -> None:
    assert os.environ.get("OPENAI_API_KEY"), "set OPENAI_API_KEY first"
    bot = ResearchAgent()
    print("Research agent ready. Type 'quit' to exit.\n")
    while True:
        user = input("You: ").strip()
        if not user or user.lower() in ("quit", "exit"):
            break
        print(f"Agent: {bot.respond(user)}\n")


if __name__ == "__main__":
    run_cli()
