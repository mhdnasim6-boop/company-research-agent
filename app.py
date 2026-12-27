"""Start with: streamlit run app.py"""
import logging
import os
import re
import uuid

import streamlit as st
from langgraph.types import Command

from agent import build_agent, get_checkpointer, get_llm, start_input
from tools import load_tools

st.set_page_config(page_title="Company Research Agent", page_icon=":material/domain:")


@st.cache_resource(show_spinner="Starting the agent. The first start can take a minute…")
def get_agent():
    tools = load_tools()
    return build_agent(get_llm(), tools, get_checkpointer()), [t.name for t in tools]


def past_research(agent) -> dict[str, str]:
    """Every saved thread and its company, newest first."""
    threads = {}
    for saved in agent.checkpointer.list(None):
        company = saved.checkpoint["channel_values"].get("company")
        if company:
            threads.setdefault(saved.config["configurable"]["thread_id"], company)
    return threads


def run(agent_input):
    """Run the agent until it finishes or pauses, showing each step."""
    with st.status("Researching…"):
        try:
            for update in agent.stream(agent_input, config, stream_mode="updates"):
                if "agent" in update:
                    for call in update["agent"]["messages"][-1].tool_calls:
                        details = ", ".join(str(value) for value in call["args"].values())
                        st.write(f"Using `{call['name']}`: {details}")
                    if not update["agent"]["messages"][-1].tool_calls:
                        st.write("Enough information. Writing the brief…")
        except Exception:
            logging.exception("Agent failed")
            st.session_state.failed = True
    st.rerun()  # the page below shows the saved result, or a Continue button if it stopped early


def show_brief(text):
    st.markdown(text.replace("$", r"\$"))


st.title("Company Research Agent")
try:
    agent, tool_names = get_agent()
except Exception:
    logging.exception("Setup failed")
    st.error("No AI model is set up yet. Copy .env.example to .env, add your settings, then restart the app.")
    st.stop()
if "search" not in tool_names:
    st.warning("Web search is unavailable because its MCP server did not start. The other tools still work.")

with st.sidebar:
    if st.button("New research", icon=":material/add:", width="stretch"):
        st.session_state.pop("thread_id", None)
    st.caption("Past research")
    for thread_id, company in past_research(agent).items():
        if st.button(company, key=thread_id, width="stretch"):
            st.session_state.thread_id = thread_id

if "thread_id" not in st.session_state:
    with st.form("start"):
        company = st.text_input("Company name", placeholder="Infosys", max_chars=100)
        started = st.form_submit_button("Research", type="primary")
    if started and company.strip():
        st.session_state.thread_id = uuid.uuid4().hex
        config = {"configurable": {"thread_id": st.session_state.thread_id}}
        run(start_input(company.strip()))
    st.stop()

config = {"configurable": {"thread_id": st.session_state.thread_id}}
snapshot = agent.get_state(config)
state = snapshot.values
st.header(state.get("company", "Research"))

if snapshot.interrupts:
    st.info("Draft. Check it before you approve it.", icon=":material/rate_review:")
    show_brief(state["brief"])
    if state["unknown_links"]:
        st.warning("These links did not come from any tool, so check them:\n\n"
                   + "\n".join(f"- {link}" for link in state["unknown_links"]))

    with st.form("changes", clear_on_submit=True):
        changes = st.text_input("What should change?", placeholder="Show the revenue in rupees")
        ask = st.form_submit_button("Request changes")
    if ask and changes.strip():
        run(Command(resume={"approved": False, "changes": changes.strip()}))

    email_ready = bool(os.getenv("GMAIL_ADDRESS") and os.getenv("GMAIL_APP_PASSWORD"))
    if not email_ready:
        st.caption("Email is off. To turn it on, add your Gmail address and app password to .env and restart the app.")
    with st.form("approve"):
        email = st.text_input("Email it to (optional)", placeholder="name@example.com", disabled=not email_ready).strip()
        approve = st.form_submit_button("Approve brief", type="primary")
    if approve:
        if email and not re.fullmatch(r"[^@\s,;]+@[^@\s,;]+\.[^@\s,;]+", email):
            st.error("That email address does not look right.")
        else:
            run(Command(resume={"approved": True, "email": email}))

elif snapshot.next:
    if st.session_state.pop("failed", False):
        st.error("The AI model did not respond. Check your settings in .env. If you change them, restart the app.")
    st.write("This research stopped before it finished. Your progress is saved.")
    if st.button("Continue", type="primary"):
        run(None)  # carries on from the last saved step

elif state.get("approved"):
    st.success("Approved", icon=":material/check_circle:")
    if state.get("email_status"):
        st.write(state["email_status"])
    show_brief(state["brief"])
    st.download_button("Download brief", state["brief"], f"{state['company']} brief.md")
