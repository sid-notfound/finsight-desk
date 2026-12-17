"""The multi-agent LangGraph: a supervisor hub with specialist spokes and a human review gate."""

from __future__ import annotations

from typing import Any

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph

from .agents.common import DeskState
from .agents.critic import critic
from .agents.filings import filings_analyst
from .agents.finalize import finalize
from .agents.market import market_analyst
from .agents.memory import memory_agent
from .agents.review import human_review
from .agents.supervisor import supervisor
from .agents.writer import writer
from .deps import Deps

SPECIALISTS = ("market_analyst", "filings_analyst", "memory_agent", "writer", "critic")


def build_graph(deps: Deps, checkpointer: Any = None):
    """Compile the desk graph. Without a durable checkpointer, paused runs live only in memory."""
    fns = {"supervisor": supervisor, "market_analyst": market_analyst, "filings_analyst": filings_analyst,
           "memory_agent": memory_agent, "writer": writer, "critic": critic, "finalize": finalize,
           "human_review": human_review}
    g = StateGraph(DeskState)
    for name, fn in fns.items():
        g.add_node(name, (lambda f: (lambda state: f(state, deps)))(fn))
    g.add_edge(START, "supervisor")
    g.add_conditional_edges("supervisor", lambda s: s["next"], {n: n for n in (*SPECIALISTS, "finalize")})
    for n in SPECIALISTS:
        g.add_edge(n, "supervisor")
    g.add_edge("finalize", "human_review")
    g.add_conditional_edges("human_review", lambda s: "supervisor" if s.get("next") == "supervisor" else END,
                            {"supervisor": "supervisor", END: END})
    return g.compile(checkpointer=checkpointer if checkpointer is not None else InMemorySaver())
