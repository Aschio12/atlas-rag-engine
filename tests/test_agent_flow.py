import pytest

from app.agents.flow import END, START, GraphError, GraphLimitExceeded, StateGraph


async def inc(state):
    return {"n": state["n"] + 1}


def build():
    g = StateGraph()
    g.add_node("inc", inc)
    g.add_edge(START, "inc")
    g.add_conditional_edges(
        "inc", lambda s: "again" if s["n"] < 3 else "stop", {"again": "inc", "stop": END}
    )
    return g


async def test_a_loop_runs_until_its_condition_ends_it():
    assert (await build().compile().ainvoke({"n": 0}))["n"] == 3


async def test_updates_are_merged_and_the_input_is_not_mutated():
    seen = {"n": 0, "keep": "x"}

    async def tag(state):
        return {"tag": "t"}

    g = StateGraph()
    g.add_node("tag", tag)
    g.add_edge(START, "tag")
    g.add_edge("tag", END)
    out = await g.compile().ainvoke(seen)
    assert out == {"n": 0, "keep": "x", "tag": "t"} and seen == {"n": 0, "keep": "x"}


async def test_a_node_returning_nothing_changes_nothing():
    async def noop(state):
        return None

    g = StateGraph()
    g.add_node("noop", noop)
    g.add_edge(START, "noop")
    g.add_edge("noop", END)
    assert await g.compile().ainvoke({"a": 1}) == {"a": 1}


async def test_a_loop_that_never_ends_is_stopped():
    g = StateGraph()
    g.add_node("inc", inc)
    g.add_edge(START, "inc")
    g.add_edge("inc", "inc")
    with pytest.raises(GraphLimitExceeded):
        await g.compile().ainvoke({"n": 0}, max_steps=10)


async def test_the_step_budget_is_exact():
    assert (await build().compile().ainvoke({"n": 0}, max_steps=3))["n"] == 3
    with pytest.raises(GraphLimitExceeded):
        await build().compile().ainvoke({"n": 0}, max_steps=2)


async def test_a_router_naming_an_unknown_branch_is_an_error():
    g = StateGraph()
    g.add_node("inc", inc)
    g.add_edge(START, "inc")
    g.add_conditional_edges("inc", lambda s: "sideways", {"on": END})
    with pytest.raises(GraphError, match="sideways"):
        await g.compile().ainvoke({"n": 0})


@pytest.mark.parametrize(
    "mistake",
    [
        lambda g: g.add_edge("inc", "nowhere"),
        lambda g: g.add_edge("ghost", END),
        lambda g: g.add_conditional_edges("inc", lambda s: "x", {"x": "nowhere"}),
        lambda g: g.add_edge("inc", START),
    ],
)
def test_a_badly_wired_graph_fails_when_compiled(mistake):
    g = StateGraph()
    g.add_node("inc", inc)
    g.add_edge(START, "inc")
    mistake(g)
    with pytest.raises(GraphError):
        g.compile()


def test_structural_mistakes_are_caught_early():
    g = StateGraph()
    g.add_node("a", inc)
    with pytest.raises(GraphError, match="no edge from START"):
        g.compile()
    g.add_edge(START, "a")
    with pytest.raises(GraphError, match="no outgoing edge"):
        g.compile()
    with pytest.raises(GraphError):
        g.add_node("a", inc)
    with pytest.raises(GraphError):
        g.add_node(END, inc)
    g.add_edge("a", END)
    with pytest.raises(GraphError, match="already has"):
        g.add_edge("a", END)
    with pytest.raises(GraphError, match="already has"):
        g.add_conditional_edges("a", lambda s: "x", {"x": END})
    g.compile()
