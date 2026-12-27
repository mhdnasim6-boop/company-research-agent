"""The six tools the agent can choose from.

Five are plain Python functions. The sixth, web search, comes from an MCP server.
The LLM reads each function's docstring to decide when to use it.
"""
import asyncio
import logging
import sys
import time
from pathlib import Path

import requests
import yfinance as yf
from ddgs import DDGS
from langchain_core.tools import StructuredTool, tool
from langchain_mcp_adapters.client import MultiServerMCPClient

HEADERS = {"User-Agent": "company-research-agent/1.0 (student project)"}


def get_json(url: str, params: dict) -> dict:
    for wait in (3, 10, None):
        response = requests.get(url, params=params, headers=HEADERS, timeout=15)
        if response.status_code != 429 or wait is None:  # 429 means "too many requests, slow down"
            break
        time.sleep(wait)
    response.raise_for_status()
    return response.json()


def is_listed(wikidata_id: str) -> str:
    """Wikidata is Wikipedia's fact database. Its property P414 means "stock exchange"."""
    data = get_json("https://www.wikidata.org/w/api.php", {
        "action": "wbgetclaims", "format": "json", "entity": wikidata_id, "property": "P414"})
    # A listing with an end date (P582) is an old one.
    current = [c for c in data.get("claims", {}).get("P414", []) if "P582" not in c.get("qualifiers", {})]
    return ("yes, so get_stock_price and get_financials will work" if current
            else "no, so get_stock_price and get_financials will not work")


@tool
def get_company_profile(company: str) -> str:
    """Get background facts about a company from Wikipedia, and whether it is listed on a stock market.
    Use this first."""
    data = get_json("https://en.wikipedia.org/w/api.php", {
        "action": "query", "format": "json", "generator": "search", "gsrsearch": f"{company} company",
        "gsrlimit": 1, "prop": "extracts|info|pageprops", "exintro": 1, "explaintext": 1,
        "inprop": "url", "ppprop": "wikibase_item"})
    pages = list(data.get("query", {}).get("pages", {}).values())
    if not pages:
        return f"No Wikipedia page found for {company}."
    page = pages[0]
    wikidata_id = page.get("pageprops", {}).get("wikibase_item")
    listed = is_listed(wikidata_id) if wikidata_id else "unknown"
    return (f"{page['title']}\n{page.get('extract', '')[:2000]}\n"
            f"Listed on a stock market: {listed}\nSource: {page['fullurl']}")


@tool
def search_news(query: str) -> str:
    """Search for news from the past month. Returns dated headlines with links."""
    articles = DDGS().news(query, timelimit="m", max_results=6)
    return "\n\n".join(f"{a['date'][:10]} | {a['title']} ({a['source']})\n{a['body']}\nSource: {a['url']}"
                       for a in articles) or "No recent news found."


@tool
def get_stock_price(ticker: str) -> str:
    """Get the latest share price and one-year change. Only for companies listed on a stock market.
    Needs this company's own Yahoo Finance ticker. Indian tickers end in .NS."""
    stock = yf.Ticker(ticker)
    prices = stock.history(period="1y")["Close"].dropna()
    if prices.empty:
        return f"No share price found for ticker {ticker}. The ticker may be wrong or the company may be private."
    latest, change = prices.iloc[-1], 100 * (prices.iloc[-1] / prices.iloc[0] - 1)
    details = stock.history_metadata
    return (f"{details.get('longName', ticker)} ({ticker}): {latest:.2f} {details.get('currency', '')} "
            f"on {prices.index[-1]:%Y-%m-%d}, {change:+.1f}% since {prices.index[0]:%Y-%m-%d}\n"
            f"Source: https://finance.yahoo.com/quote/{ticker}")


@tool
def get_financials(ticker: str) -> str:
    """Get yearly revenue, net profit and market value. Only for companies listed on a stock market.
    Needs this company's own Yahoo Finance ticker. Indian tickers end in .NS."""
    info = yf.Ticker(ticker).info
    if not info.get("marketCap"):
        return f"No financials found for ticker {ticker}. The ticker may be wrong or the company may be private."

    def money(key, currency_key):
        value = info.get(key)
        return f"{value:,.0f} {info.get(currency_key, '')}" if value is not None else "not available"

    # A company can report in one currency and trade in another, so each figure keeps its own.
    return (f"{info.get('longName', ticker)} ({ticker}), last 12 months\n"
            f"Revenue: {money('totalRevenue', 'financialCurrency')}\n"
            f"Net profit: {money('netIncomeToCommon', 'financialCurrency')}\n"
            f"Market value: {money('marketCap', 'currency')}\n"
            f"Source: https://finance.yahoo.com/quote/{ticker}")


@tool
def convert_currency(amount: float, from_currency: str, to_currency: str) -> str:
    """Convert an amount between currencies at the latest rate. Uses three-letter codes such as USD or INR."""
    base, target = from_currency.upper(), to_currency.upper()
    if base == target:
        return f"{amount:,.2f} {base}"
    data = get_json("https://api.frankfurter.dev/v1/latest", {"base": base, "symbols": target})
    rate = data["rates"][target]
    return (f"{amount:,.2f} {base} = {amount * rate:,.2f} {target} (rate {rate} on {data['date']})\n"
            "Source: https://frankfurter.dev")


def load_mcp_search() -> list:
    """Connect to the DuckDuckGo MCP server and take only its search tool."""
    client = MultiServerMCPClient({"duckduckgo": {
        "transport": "stdio",
        # uvx runs the server in its own environment, so its packages cannot clash with ours.
        "command": str(Path(sys.executable).parent / "uvx"),
        "args": ["duckduckgo-mcp-server==0.8.0", "--search-backend", "httpx"],
        "env": {"DDG_REF_URL_THRESHOLD": "0"},  # always show full links
    }})
    try:
        # The first start downloads the server, so it can take a while.
        server_tools = asyncio.run(asyncio.wait_for(client.get_tools(), timeout=120))
    except Exception:
        logging.exception("MCP search server did not start; continuing without it")
        return []

    def make_sync(mcp_tool):
        # MCP tools are async. This wrapper lets our simple, non-async graph call them.
        def call(**arguments):
            result = asyncio.run(asyncio.wait_for(mcp_tool.ainvoke(arguments), timeout=60))
            return "\n".join(block["text"] for block in result if block["type"] == "text")
        return StructuredTool(name=mcp_tool.name, description=mcp_tool.description,
                              args_schema=mcp_tool.args_schema, func=call)

    return [make_sync(t) for t in server_tools if t.name == "search"]


def load_tools() -> list:
    return [get_company_profile, search_news, get_stock_price, get_financials, convert_currency,
            *load_mcp_search()]
