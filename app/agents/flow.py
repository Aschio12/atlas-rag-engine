"""A small state-graph runner for the agent loop (Phase 5.2).

The agent is defined the way LangGraph defines graphs: named nodes (async functions from the
current state to a partial update), plain edges, and conditional edges (a function from the state to
the name of the next node). The same definition runs on this runner, which is about eighty lines
and has no dependencies; it covers what the loop needs (no checkpointing, no parallel branches) and
checks the graph when it is compiled, so a typo in a node name fails at start-up, not mid-run.
"""

from __future__ import annotations

from collections.abc import Awaitable, Callable, Mapping
from typing import Any

START = "__start__"
END = "__end__"

Node = Callable[[dict[str, Any]], Awaitable[Mapping[str, Any] | None]]
Router = Callable[[dict[str, Any]], str]


class GraphError(ValueError):
    """The graph is not well formed."""


class GraphLimitExceeded(RuntimeError):
    """A run took more steps than allowed (a loop that does not end)."""


class StateGraph:
    def __init__(self) -> None:
        self._nodes: dict[str, Node] = {}
        self._edges: dict[str, str] = {}
        self._conditional: dict[str, tuple[Router, dict[str, str]]] = {}

    def add_node(self, name: str, node: Node) -> None:
        if name in (START, END) or name in self._nodes:
            raise GraphError(f"cannot add node {name!r}")
        self._nodes[name] = node

    def add_edge(self, source: str, target: str) -> None:
        if source in self._edges or source in self._conditional:
            raise GraphError(f"{source!r} already has an outgoing edge")
        self._edges[source] = target

    def add_conditional_edges(self, source: str, router: Router, mapping: dict[str, str]) -> None:
        if source in self._edges or source in self._conditional:
            raise GraphError(f"{source!r} already has an outgoing edge")
        self._conditional[source] = (router, dict(mapping))

    def compile(self) -> CompiledGraph:
        known = {*self._nodes, START, END}
        if START not in self._edges:
            raise GraphError("the graph has no edge from START")
        targets = [
            *self._edges.values(),
            *(t for _, m in self._conditional.values() for t in m.values()),
        ]
        for name in [*self._edges, *self._conditional]:
            if name not in known or name == END:
                raise GraphError(f"edge from unknown node {name!r}")
        for target in targets:
            if target not in known or target == START:
                raise GraphError(f"edge to unknown node {target!r}")
        for name in self._nodes:
            if name not in self._edges and name not in self._conditional:
                raise GraphError(f"node {name!r} has no outgoing edge")
        return CompiledGraph(dict(self._nodes), dict(self._edges), dict(self._conditional))


class CompiledGraph:
    def __init__(self, nodes, edges, conditional) -> None:
        self._nodes, self._edges, self._conditional = nodes, edges, conditional

    def _next(self, current: str, state: dict[str, Any]) -> str:
        if current in self._conditional:
            router, mapping = self._conditional[current]
            key = router(state)
            if key not in mapping:
                raise GraphError(
                    f"the router after {current!r} returned {key!r}, "
                    f"expected one of {sorted(mapping)}"
                )
            return mapping[key]
        return self._edges[current]

    async def ainvoke(self, state: dict[str, Any], max_steps: int = 200) -> dict[str, Any]:
        """Run from START to END. Each node's returned mapping updates the state."""
        state = dict(state)
        current = self._edges[START]
        for _ in range(max_steps):
            if current == END:
                return state
            update = await self._nodes[current](state)
            state = {**state, **(update or {})}
            current = self._next(current, state)
        if current == END:
            return state
        raise GraphLimitExceeded(f"the graph did not finish within {max_steps} steps")
