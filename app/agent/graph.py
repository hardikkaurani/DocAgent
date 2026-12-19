"""LangGraph ReAct-style agent: multi-step tool-calling loop over AGENT_TOOLS."""

import time
from functools import lru_cache

from langchain_core.messages import AIMessage, ToolMessage
from langgraph.prebuilt import create_react_agent

from app.agent.tools import AGENT_TOOLS, reset_scoped_doc_id, set_scoped_doc_id
from app.generation.llm import get_llm
from app.schemas import ToolCallLog

SYSTEM_PROMPT = """You are DocAgent, an assistant that answers questions about \
the user's uploaded documents and can use tools for calculations, web search, \
and OCR.

Rules:
- If the question mentions "the document(s)", "the report", "according to", \
or could plausibly be answered by the user's uploaded files, you MUST call \
retrieve_documents BEFORE answering that part of the question. Never guess \
document contents from general knowledge, and never use web_search as a \
substitute for retrieve_documents.
- Use web_search only for information that is clearly outside any uploaded \
document (current events, general facts).
- Use calculator for arithmetic.
- When you use retrieved content in your final answer, cite it by including \
the literal chunk_id in square brackets right after the relevant sentence, \
e.g. "...as stated in the report [abc123_p2_c1]."
- Be explicit when you are not grounding part of an answer in retrieved \
documents.
"""


@lru_cache
def get_agent():
    llm = get_llm(json_mode=False)
    return create_react_agent(llm, AGENT_TOOLS, prompt=SYSTEM_PROMPT)


def run_agent(message: str, doc_id: str | None = None) -> tuple[str, list[ToolCallLog]]:
    agent = get_agent()
    tool_calls: list[ToolCallLog] = []
    pending: dict[str, tuple[str, dict, float]] = {}

    prompt_message = message
    if doc_id:
        prompt_message = f"[Scoped to document doc_id={doc_id}]\n{message}"

    token = set_scoped_doc_id(doc_id)
    try:
        result = agent.invoke({"messages": [("human", prompt_message)]})
    finally:
        reset_scoped_doc_id(token)

    messages = result["messages"]

    for msg in messages:
        if isinstance(msg, AIMessage) and msg.tool_calls:
            for call in msg.tool_calls:
                pending[call["id"]] = (call["name"], call["args"], time.perf_counter())
        elif isinstance(msg, ToolMessage) and msg.tool_call_id in pending:
            name, args, call_start = pending.pop(msg.tool_call_id)
            tool_calls.append(
                ToolCallLog(
                    tool=name,
                    input=args,
                    output=str(msg.content)[:2000],
                    latency_ms=(time.perf_counter() - call_start) * 1000,
                )
            )

    final_text = messages[-1].content if messages else ""
    return final_text, tool_calls
