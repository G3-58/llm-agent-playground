# LLM Agent Playground

Progressive LangGraph / LangChain examples — from basic tool calling to self-improving loops.  
从基础工具调用到自我改进循环的 LangGraph 渐进式示例。

## Examples

| File | Pattern | Key Concepts |
|---|---|---|
| `01_basic_agent.py` | ReAct Agent + Tools | Tool calling, safe eval, memory |
| `02_langgraph_state.py` | StateGraph Basics | Typed state, linear pipeline, fan-out |
| `03_conditional_routing.py` | Conditional Edges | Router pattern, multi-branch dispatch |
| `04_self_improving_loop.py` | Cyclic Graph | Self-reflection loop, quality scoring |

## Architecture Patterns Illustrated

```
01 - Tool Calling Agent
   User → [Agent] → [Tool A / B / C] → Response

02 - Linear Pipeline
   START → [Node A] → [Node B] → [Node C] → END

   Fan-out + Merge
   START → [Split] → [Branch A]  ↘
                  → [Branch B]  → [Merge] → END

03 - Conditional Routing
   START → [Router] →┬→ [Handler A] → END
                     ├→ [Handler B] → END
                     └→ [Handler C] → END

04 - Self-Improving Loop
   START → [Generate] → [Score] →(low)→ [Generate]
                               →(high)→ END
```

## Quick Start

```bash
git clone https://github.com/G3-58/llm-agent-playground.git
cd llm-agent-playground
pip install -r requirements.txt
cp .env.example .env   # add your DASHSCOPE_API_KEY
python 01_basic_agent.py
```

## Notes

- **Safe calculator**: `01_basic_agent.py` uses `ast.parse` instead of `eval()` to prevent code injection
- **State reducers**: `02` shows how `Annotated[list, operator.add]` auto-appends instead of replacing
- **Cycle detection**: LangGraph detects infinite loops — always pair cycles with a termination condition

## Tech Stack

- **LangGraph** ≥ 0.1
- **LangChain** ≥ 0.2
- **Qwen (通义千问)** via DashScope API
