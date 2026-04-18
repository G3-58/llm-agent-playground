"""
02 - LangGraph: Stateful Multi-Step Workflows
===============================================
Demonstrates: StateGraph basics — nodes, edges, typed state, state reducers

Two examples:
  A) Simple linear pipeline: increment → double → report
  B) Parallel branch merge: two branches computed simultaneously

Run: python 02_langgraph_state.py
"""

from typing import TypedDict, Annotated
import operator
from langgraph.graph import StateGraph, START, END


# ══════════════════════════════════════════════════════════════════════════════
# Example A: Linear Pipeline
# Flow: START → increment → double → report → END
# ══════════════════════════════════════════════════════════════════════════════

class CounterState(TypedDict):
    count: int
    # Annotated with operator.add means each update *appends* to the list
    history: Annotated[list[str], operator.add]


def increment_node(state: CounterState) -> dict:
    """Add 1 to the counter."""
    new_count = state["count"] + 1
    return {
        "count": new_count,
        "history": [f"increment: {state['count']} → {new_count}"],
    }


def double_node(state: CounterState) -> dict:
    """Double the counter."""
    new_count = state["count"] * 2
    return {
        "count": new_count,
        "history": [f"double:    {state['count']} → {new_count}"],
    }


def report_node(state: CounterState) -> dict:
    """Log the final result."""
    return {"history": [f"final:     {state['count']}"]}


def build_pipeline_graph():
    g = StateGraph(CounterState)
    g.add_node("increment", increment_node)
    g.add_node("double",    double_node)
    g.add_node("report",    report_node)

    g.add_edge(START,       "increment")
    g.add_edge("increment", "double")
    g.add_edge("double",    "report")
    g.add_edge("report",    END)
    return g.compile()


# ══════════════════════════════════════════════════════════════════════════════
# Example B: Fan-out then Merge
# Flow: START → split → [branch_a, branch_b] → merge → END
# ══════════════════════════════════════════════════════════════════════════════

class PipelineState(TypedDict):
    value: int
    branch_a_result: int
    branch_b_result: int
    final: int


def split_node(state: PipelineState) -> dict:
    return {}   # Nothing to do; just a logical entry point


def branch_a(state: PipelineState) -> dict:
    """Square the value."""
    return {"branch_a_result": state["value"] ** 2}


def branch_b(state: PipelineState) -> dict:
    """Cube the value."""
    return {"branch_b_result": state["value"] ** 3}


def merge_node(state: PipelineState) -> dict:
    """Sum both branch results."""
    return {"final": state["branch_a_result"] + state["branch_b_result"]}


def build_fanout_graph():
    g = StateGraph(PipelineState)
    g.add_node("split",    split_node)
    g.add_node("branch_a", branch_a)
    g.add_node("branch_b", branch_b)
    g.add_node("merge",    merge_node)

    g.add_edge(START,      "split")
    g.add_edge("split",    "branch_a")
    g.add_edge("split",    "branch_b")
    g.add_edge("branch_a", "merge")
    g.add_edge("branch_b", "merge")
    g.add_edge("merge",    END)
    return g.compile()


# ── Demo ─────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("=" * 50)
    print("Example A: Linear Pipeline (start=5)")
    print("=" * 50)
    pipeline = build_pipeline_graph()
    result = pipeline.invoke({"count": 5, "history": ["start: 5"]})
    print("Execution trace:")
    for step in result["history"]:
        print(f"  {step}")
    print(f"Final count: {result['count']}")

    print()
    print("=" * 50)
    print("Example B: Fan-out → Merge (value=4)")
    print("  branch_a: 4² = 16")
    print("  branch_b: 4³ = 64")
    print("  merge:    16 + 64 = 80")
    print("=" * 50)
    fanout = build_fanout_graph()
    result2 = fanout.invoke({"value": 4, "branch_a_result": 0, "branch_b_result": 0, "final": 0})
    print(f"branch_a result : {result2['branch_a_result']}")
    print(f"branch_b result : {result2['branch_b_result']}")
    print(f"merged  final   : {result2['final']}")
