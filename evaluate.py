"""Test how well the agent chooses tools: python evaluate.py

Correct means both of these are true:
- it used a stock tool for a listed company, or did not for a private one
- it did the basic research every brief needs: profile, news and web search
It stops before writing the brief, to save time and cost.
"""
import json
import os
from concurrent.futures import ThreadPoolExecutor
from datetime import date

from langgraph.checkpoint.memory import InMemorySaver

from agent import ALWAYS_NEEDED, FOLDER, SEARCH_TOPICS, build_agent, get_llm, start_input
from tools import load_tools

LISTED = ["Infosys", "Tata Consultancy Services", "Reliance Industries", "HDFC Bank", "Apple",
          "Microsoft", "Toyota", "Nestle", "Samsung Electronics", "Siemens"]
PRIVATE = ["Zoho", "Cargill", "IKEA", "LEGO", "Rolex", "Huawei", "Aldi", "Patagonia", "Deloitte",
           "Bloomberg LP"]
STOCK_TOOLS = {"get_stock_price", "get_financials"}


def check(agent, company: str, listed: bool) -> dict:
    config = {"configurable": {"thread_id": company}}
    try:
        result = agent.invoke(start_input(company), config, interrupt_before=["write_brief"])
    except Exception as error:
        return {"company": company, "listed": listed, "error": repr(error)[:200]}
    used = [call["name"] for m in result["messages"] for call in getattr(m, "tool_calls", [])]
    searches = [call["args"].get("query", "").lower() for m in result["messages"]
                for call in getattr(m, "tool_calls", []) if call["name"] == "search"]
    stock_choice = bool(STOCK_TOOLS & set(used)) == listed
    research_done = set(ALWAYS_NEEDED) <= set(used)
    return {"company": company, "listed": listed, "tools": used, "stock_choice": stock_choice,
            "research_done": research_done, "topics": [t for t in SEARCH_TOPICS if any(t in q for q in searches)],
            "correct": stock_choice and research_done}


def main():
    agent = build_agent(get_llm(), load_tools(), InMemorySaver())
    companies = [(c, True) for c in LISTED] + [(c, False) for c in PRIVATE]
    with ThreadPoolExecutor(3) as pool:  # a few at a time, so the free search is not overloaded
        results = list(pool.map(lambda item: check(agent, *item), companies))

    for r in results:
        label = "ERROR  " if "error" in r else "correct" if r["correct"] else "WRONG  "
        print(label, r["company"], "-", r.get("error") or ", ".join(r["tools"]))
    finished = [r for r in results if "error" not in r]
    correct = sum(r["correct"] for r in finished)
    if len(finished) < len(results):
        print(f"\n{len(results) - len(finished)} companies failed to run. Fix that and run again before using a score.")
    if finished:
        print(f"\nRight choice on stock tools: {sum(r['stock_choice'] for r in finished)}/{len(finished)}")
        print(f"Basic research done: {sum(r['research_done'] for r in finished)}/{len(finished)}")
        for topic in SEARCH_TOPICS:
            print(f"Searched for {topic} (not part of the score): "
                  f"{sum(topic in r['topics'] for r in finished)}/{len(finished)}")
        print(f"Tool-selection accuracy (both): {correct}/{len(finished)} ({correct / len(finished):.0%})")
    model = os.getenv("LLM_MODEL") or "openai:gpt-6-luna"
    (FOLDER / "eval_results.json").write_text(
        json.dumps({"date": str(date.today()), "model": model, "results": results}, indent=2))


if __name__ == "__main__":
    main()
