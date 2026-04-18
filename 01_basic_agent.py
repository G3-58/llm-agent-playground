"""
01 - Basic Agent with Tool Calling
====================================
Demonstrates: LangChain Agent + custom tools + conversation memory

Tools:
  - get_weather(city)      : Mock weather lookup
  - safe_calculator(expr)  : Safe arithmetic evaluation
  - search_knowledge(query): In-memory knowledge base lookup

Run: python 01_basic_agent.py
"""

import os
import ast
import operator
from dotenv import load_dotenv
from langchain.agents import create_react_agent, AgentExecutor
from langchain_core.tools import tool
from langchain_community.chat_models import ChatTongyi
from langchain_core.prompts import PromptTemplate
from langgraph.checkpoint.memory import MemorySaver

load_dotenv()

# ── LLM ─────────────────────────────────────────────────────────────────────

llm = ChatTongyi(
    model="qwen-plus",
    temperature=0.7,
    dashscope_api_key=os.getenv("DASHSCOPE_API_KEY"),
)

# ── Tools ────────────────────────────────────────────────────────────────────

@tool
def get_weather(city: str) -> str:
    """Get current weather for a city (mock data for demo)."""
    mock_data = {
        "北京": "晴天，15-25°C，微风",
        "上海": "多云，18-28°C，东南风3级",
        "深圳": "小雨，22-30°C，湿度85%",
        "杭州": "晴间多云，16-26°C",
    }
    return mock_data.get(city, f"暂无 {city} 的天气数据（请尝试：北京、上海、深圳、杭州）")


# Safe calculator: only allows arithmetic, no arbitrary code execution
_ALLOWED_OPERATORS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
    ast.USub: operator.neg,
}

def _safe_eval(expr: str) -> float:
    """Evaluate a math expression safely without using eval()."""
    def _eval(node):
        if isinstance(node, ast.Constant):
            return node.value
        elif isinstance(node, ast.BinOp):
            op_type = type(node.op)
            if op_type not in _ALLOWED_OPERATORS:
                raise ValueError(f"Unsupported operator: {op_type}")
            return _ALLOWED_OPERATORS[op_type](_eval(node.left), _eval(node.right))
        elif isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
            return -_eval(node.operand)
        else:
            raise ValueError(f"Unsupported expression type: {type(node)}")
    tree = ast.parse(expr, mode="eval")
    return _eval(tree.body)


@tool
def safe_calculator(expression: str) -> str:
    """
    Safely evaluate a mathematical expression.
    Supports: +, -, *, /, ** (power)
    Example: '123 * 456', '(10 + 5) / 3', '2 ** 10'
    """
    try:
        result = _safe_eval(expression)
        return f"{expression} = {result}"
    except ZeroDivisionError:
        return "错误：除数不能为零"
    except Exception as e:
        return f"计算失败，请检查表达式格式。({e})"


@tool
def search_knowledge(query: str) -> str:
    """Search an in-memory knowledge base for AI/ML concepts."""
    knowledge_base = {
        "LangChain": "LangChain 是用于构建 LLM 应用的框架，提供工具调用、记忆管理、链式调用等能力。",
        "LangGraph": "LangGraph 是 LangChain 生态中的图编排框架，支持有状态的多步骤 Agent 工作流。",
        "RAG": "检索增强生成（RAG）通过实时检索外部知识库来增强 LLM 的回答质量，减少幻觉。",
        "Agent": "AI Agent 是能够感知环境、规划行动、调用工具并迭代完成任务的 LLM 应用范式。",
        "向量数据库": "向量数据库（如 Chroma、Milvus、Pinecone）将文本嵌入为向量，支持语义相似度搜索。",
        "提示工程": "提示工程是通过精心设计输入提示来引导 LLM 输出高质量结果的方法论。",
    }
    for key, value in knowledge_base.items():
        if key in query:
            return value
    # Fuzzy match
    for key, value in knowledge_base.items():
        if any(word in query for word in key):
            return value
    return f"知识库中暂无关于「{query}」的条目。可查询：{', '.join(knowledge_base.keys())}"


# ── Agent ────────────────────────────────────────────────────────────────────

tools = [get_weather, safe_calculator, search_knowledge]

# ReAct prompt template
react_prompt = PromptTemplate.from_template("""你是一个专业的中文助手。请认真分析用户问题，选择合适的工具来回答。

可用工具:
{tools}

工具名称: {tool_names}

格式：
Question: 用户问题
Thought: 我的分析
Action: 工具名
Action Input: 工具输入
Observation: 工具输出
... (可重复 Thought/Action/Observation)
Thought: 我知道最终答案了
Final Answer: 最终回答

Begin!

Question: {input}
Thought:{agent_scratchpad}""")

agent = create_react_agent(llm=llm, tools=tools, prompt=react_prompt)
agent_executor = AgentExecutor(agent=agent, tools=tools, verbose=True, handle_parsing_errors=True)


# ── Demo ─────────────────────────────────────────────────────────────────────

def run_demo():
    test_queries = [
        "北京今天天气怎么样？",
        "帮我计算 (123 + 456) * 7",
        "什么是 RAG？",
    ]
    print("=" * 50)
    print("Demo: Basic Agent with Tool Calling")
    print("=" * 50)
    for query in test_queries:
        print(f"\n用户: {query}")
        result = agent_executor.invoke({"input": query})
        print(f"助手: {result['output']}")


if __name__ == "__main__":
    run_demo()
