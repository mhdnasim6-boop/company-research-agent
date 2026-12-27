"""Checks every path through the graph. Uses a scripted LLM and tools, so it needs no key or internet."""
from langchain_core.messages import AIMessage, ToolMessage
from langchain_core.tools import tool
from langgraph.checkpoint.memory import InMemorySaver
from langgraph.types import Command

from agent import (
    MAX_CALLS_PER_ROUND, MAX_TOOL_ROUNDS, build_agent, get_checkpointer, limit_tool_calls, start_input,
)

CONFIG = {"configurable": {"thread_id": "test"}}


@tool
def search(query: str) -> str:
    """Search."""
    return "Acme makes rockets. Source: https://acme.example/about"


@tool
def broken(query: str) -> str:
    """Always fails."""
    raise ConnectionError("service down")


class FakeLLM:
    """Plays back a list of tool names to call, then says DONE. Writes numbered briefs."""

    def __init__(self, plan=("search",), brief="Rockets [source](https://acme.example/about)"):
        self.plan, self.brief, self.count, self.briefs = list(plan), brief, 0, 0

    def bind_tools(self, tools):
        outer = self

        class WithTools:
            def invoke(self, messages):
                outer.count += 1
                outer.last_note = messages[-1].text
                if not outer.plan:
                    return AIMessage("DONE")
                call = {"name": outer.plan.pop(0), "args": {"query": "acme"}, "id": f"call{outer.count}"}
                return AIMessage("", tool_calls=[call])
        return WithTools()

    def invoke(self, messages):
        self.briefs += 1
        return AIMessage(f"{self.brief} v{self.briefs}")


def start(llm, saver=None, sent=None):
    sender = (lambda *args: sent.append(args)) if sent is not None else None
    agent = build_agent(llm, [search, broken], saver or InMemorySaver(), sender)
    return agent, agent.invoke(start_input("Acme"), CONFIG)


def test_uses_tool_then_pauses_for_review():
    agent, result = start(FakeLLM())
    assert any(isinstance(m, ToolMessage) for m in result["messages"])
    assert result["brief"].endswith("v1") and result["unknown_links"] == []
    assert agent.get_state(CONFIG).interrupts


def test_approve_without_email_sends_nothing():
    sent = []
    agent, _ = start(FakeLLM(), sent=sent)
    result = agent.invoke(Command(resume={"approved": True}), CONFIG)
    assert result["approved"] and sent == [] and not agent.get_state(CONFIG).next


def test_email_is_sent_only_after_approval():
    sent = []
    agent, _ = start(FakeLLM(), sent=sent)
    assert sent == []
    agent.invoke(Command(resume={"approved": True, "email": "a@b.co"}), CONFIG)
    assert len(sent) == 1 and sent[0][0] == "a@b.co"


def test_email_failure_keeps_the_brief(monkeypatch):
    monkeypatch.delenv("GMAIL_ADDRESS", raising=False)
    agent, _ = start(FakeLLM())
    result = agent.invoke(Command(resume={"approved": True, "email": "a@b.co"}), CONFIG)
    assert "could not be sent" in result["email_status"] and result["brief"]


def test_changes_go_back_to_the_agent():
    llm = FakeLLM()
    agent, _ = start(llm)
    llm.plan = ["search"]  # the change needs one more search
    result = agent.invoke(Command(resume={"approved": False, "changes": "add prices"}), CONFIG)
    assert result["brief"].endswith("v2")
    assert "add prices" in llm.last_note  # the agent is told about the change on every round
    assert any("add prices" in m.text for m in result["messages"])
    assert agent.get_state(CONFIG).interrupts  # asks for review again


def test_agent_is_told_which_searches_are_missing():
    llm = FakeLLM(plan=[])
    start(llm)
    assert "Acme products" in llm.last_note and "Acme competitors" in llm.last_note


def test_tool_loop_has_a_limit():
    llm = FakeLLM(plan=["search"] * 50)
    _, result = start(llm)
    assert llm.count == MAX_TOOL_ROUNDS and result["brief"]


def test_repeated_and_extra_calls_are_dropped():
    def reply(queries):
        return AIMessage("", tool_calls=[{"name": "search", "args": {"query": q}, "id": str(i)}
                                         for i, q in enumerate(queries)])
    assert len(limit_tool_calls(reply(["a", "b", "a", "b"])).tool_calls) == 2
    assert len(limit_tool_calls(reply("abcdefghij")).tool_calls) == MAX_CALLS_PER_ROUND


def test_failed_tool_does_not_stop_the_agent():
    _, result = start(FakeLLM(plan=["broken", "search"]))
    assert any("This tool failed" in m.text for m in result["messages"]) and result["brief"]


def test_made_up_links_are_flagged():
    _, result = start(FakeLLM(brief="See [source](https://fake.example/x)"))
    assert result["unknown_links"] == ["https://fake.example/x"]


def test_paused_brief_survives_a_restart(tmp_path):
    path = tmp_path / "test.db"
    first = get_checkpointer(path)
    start(FakeLLM(), saver=first)
    first.conn.close()

    agent = build_agent(FakeLLM(), [search], get_checkpointer(path))
    assert agent.get_state(CONFIG).interrupts
    result = agent.invoke(Command(resume={"approved": True}), CONFIG)
    assert result["approved"] and result["brief"].endswith("v1")  # the same draft, not a new one
