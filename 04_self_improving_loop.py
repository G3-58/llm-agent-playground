"""
04 - Self-Improving Agent Loop
================================
Demonstrates: Cycles in LangGraph — a node that loops back on itself
until a quality threshold is met (or max iterations reached).

This is the foundational pattern behind:
  - Reflection agents (critique + revise)
  - Self-RAG (retrieve → generate → evaluate → re-retrieve if needed)
  - RLHF-style iterative refinement

Flow:
  START → generate → check ──(score < threshold)──→ generate (loop)
                           ──(score ≥ threshold)──→ END

Run: python 04_self_improving_loop.py
"""

import os
from typing import TypedDict, Annotated
import operator
from dotenv import load_dotenv
from langgraph.graph import StateGraph, START, END
from langchain_community.chat_models import ChatTongyi
from langchain_core.prompts import ChatPromptTemplate

load_dotenv()

llm = ChatTongyi(
    model="qwen-plus",
    temperature=0.8,
    dashscope_api_key=os.getenv("DASHSCOPE_API_KEY"),
)

# ── State ────────────────────────────────────────────────────────────────────

class ImproveState(TypedDict):
    question: str
    answer: str
    quality_score: float                          # 0.0 – 1.0
    iteration: Annotated[int, operator.add]       # auto-increments
    max_iterations: int
    history: Annotated[list[str], operator.add]   # audit trail


# ── Prompts ───────────────────────────────────────────────────────────────────

generate_prompt = ChatPromptTemplate.from_template("""
问题: {question}

上一版本答案 (如果有): {prev_answer}
迭代次数: {iteration}

请提供一个{quality_hint}的答案。
""")

score_prompt = ChatPromptTemplate.from_template("""
问题: {question}
答案: {answer}

请给这个答案打分（0.0到1.0），评估维度：准确性、完整性、清晰度。
只返回一个浮点数，例如: 0.75
""")


# ── Nodes ────────────────────────────────────────────────────────────────────

def generate_node(state: ImproveState) -> dict:
    """Generate or improve an answer."""
    iteration = state.get("iteration", 0)
    quality_hints = ["简短基础", "更详细完整", "深度全面、有例子支撑"]
    hint = quality_hints[min(iteration, len(quality_hints) - 1)]

    result = (generate_prompt | llm).invoke({
        "question":    state["question"],
        "prev_answer": state.get("answer", "（暂无）"),
        "iteration":   iteration,
        "quality_hint": hint,
    })
    answer = result.content.strip()

    return {
        "answer":    answer,
        "iteration": 1,   # +1 via reducer
        "history":   [f"[Iter {iteration + 1}] Generated ({hint})"],
    }


def score_node(state: ImproveState) -> dict:
    """Score the current answer."""
    try:
        result = (score_prompt | llm).invoke({
            "question": state["question"],
            "answer":   state["answer"],
        })
        score = float(result.content.strip().split()[0])
        score = max(0.0, min(1.0, score))   # clamp to [0, 1]
    except (ValueError, IndexError):
        score = 0.5   # fallback

    return {
        "quality_score": score,
        "history": [f"[Score] {score:.2f}"],
    }


def should_continue(state: ImproveState) -> str:
    """Decide: loop back or finish."""
    if state["quality_score"] >= 0.8:
        return "done"
    if state.get("iteration", 0) >= state["max_iterations"]:
        return "done"
    return "improve"


# ── Graph ─────────────────────────────────────────────────────────────────────

def build_loop_graph():
    g = StateGraph(ImproveState)
    g.add_node("generate", generate_node)
    g.add_node("score",    score_node)

    g.add_edge(START,      "generate")
    g.add_edge("generate", "score")

    g.add_conditional_edges(
        "score",
        should_continue,
        {"improve": "generate", "done": END},
    )
    return g.compile()


# ── Demo ─────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    app = build_loop_graph()

    question = "什么是大语言模型（LLM），它的核心原理是什么？"
    print("=" * 55)
    print(f"Demo: Self-Improving Loop")
    print(f"Question: {question}")
    print("=" * 55)

    result = app.invoke({
        "question":       question,
        "answer":         "",
        "quality_score":  0.0,
        "iteration":      0,
        "max_iterations": 3,
        "history":        [],
    })

    print("\nExecution log:")
    for entry in result["history"]:
        print(f"  {entry}")

    print(f"\nFinal answer (after {result['iteration']} iterations):")
    print(result["answer"])
    print(f"\nFinal quality score: {result['quality_score']:.2f}")
