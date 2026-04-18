"""
03 - Conditional Routing in LangGraph
=======================================
Demonstrates: add_conditional_edges — route to different nodes based on state

Example: Customer support router
  classify → route to {refund | shipping | product | general} → END

This pattern is the foundation of multi-agent systems where a "router" node
dispatches work to specialist agents.

Run: python 03_conditional_routing.py
"""

from typing import TypedDict
from langgraph.graph import StateGraph, START, END


# ── State ────────────────────────────────────────────────────────────────────

class SupportState(TypedDict):
    question: str
    category: str   # filled by classify node
    answer: str     # filled by handler nodes


# ── Nodes ────────────────────────────────────────────────────────────────────

KEYWORDS = {
    "refund":   ["退款", "退货", "退钱", "申请退"],
    "shipping": ["物流", "配送", "快递", "到哪", "几天到"],
    "product":  ["产品", "使用", "怎么用", "功能", "坏了"],
}

def classify_node(state: SupportState) -> dict:
    """Rule-based classifier (swap with LLM for production)."""
    q = state["question"]
    for category, keywords in KEYWORDS.items():
        if any(kw in q for kw in keywords):
            return {"category": category}
    return {"category": "general"}


def route_fn(state: SupportState) -> str:
    """Routing function: returns the next node name."""
    return state["category"]


def handle_refund(state: SupportState) -> dict:
    return {"answer": "【退款专员】请提供订单号，我们将在3个工作日内完成处理。"}


def handle_shipping(state: SupportState) -> dict:
    return {"answer": "【物流客服】您的包裹正在配送中，预计明日送达，请保持电话畅通。"}


def handle_product(state: SupportState) -> dict:
    return {"answer": "【产品顾问】请参阅说明书第3页，或联系售后：400-xxx-xxxx。"}


def handle_general(state: SupportState) -> dict:
    return {"answer": "【客服】感谢您的咨询！请问还有其他问题吗？"}


# ── Graph ─────────────────────────────────────────────────────────────────────

def build_support_graph():
    g = StateGraph(SupportState)

    g.add_node("classify", classify_node)
    g.add_node("refund",   handle_refund)
    g.add_node("shipping", handle_shipping)
    g.add_node("product",  handle_product)
    g.add_node("general",  handle_general)

    g.add_edge(START, "classify")

    # Key: conditional routing after classify
    g.add_conditional_edges(
        "classify",
        route_fn,
        {
            "refund":   "refund",
            "shipping": "shipping",
            "product":  "product",
            "general":  "general",
        },
    )

    # All handlers terminate
    for node in ["refund", "shipping", "product", "general"]:
        g.add_edge(node, END)

    return g.compile()


# ── Demo ─────────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    app = build_support_graph()

    test_cases = [
        "我想申请退款，订单号是123456",
        "我的快递到哪了，怎么还没到？",
        "这个产品的功能怎么使用？",
        "你好，我有个问题想问一下",
    ]

    print("=" * 55)
    print("Demo: Customer Support Router")
    print("=" * 55)
    for q in test_cases:
        result = app.invoke({"question": q, "category": "", "answer": ""})
        print(f"\n用户: {q}")
        print(f"分类: {result['category']}")
        print(f"回答: {result['answer']}")
