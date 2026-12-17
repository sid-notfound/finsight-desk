"""The multi-agent LangGraph: a supervisor hub with specialist spokes."""

from __future__ import annotations

from typing import Any

from langgraph.graph import END, START, StateGraph

from .agents.common import DeskState
from .agents.critic import critic
from .agents.filings import filings_analyst
from .agents.finalize import finalize
from .agents.market import market_analyst
from .agents.memory import memory_agent
from .agents.supervisor import supervisor
from .agents.writer import writer
from .deps import Deps

SPECIALISTS = ("market_analyst", "filings_analyst", "memory_agent", "writer", "critic")


def build_graph(deps: Deps, checkpointer: Any = None):
    fns = {"supervisor": supervisor, "market_analyst": market_analyst, "filings_analyst": filings_analyst,
           "memory_agent": memory_agent, "writer": writer, "critic": critic, "finalize": finalize}
    g = StateGraph(DeskState)
    for name, fn in fns.items():
        g.add_node(name, (lambda f: (lambda state: f(state, deps)))(fn))
    g.add_edge(START, "supervisor")
    g.add_conditional_edges("supervisor", lambda s: s["next"], {n: n for n in (*SPECIALISTS, "finalize")})
    for n in SPECIALISTS:
        g.add_edge(n, "supervisor")
    g.add_edge("finalize", END)
    return g.compile(checkpointer=checkpointer)
