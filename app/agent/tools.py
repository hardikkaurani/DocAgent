"""Agent tools: retrieval (primary grounding tool), calculator, web search
(Tavily), and on-demand OCR. Defined once here and used both by the LangGraph
agent (agent/graph.py) and re-exposed to external MCP clients (mcp_server.py)."""

import ast
import operator

from langchain_core.tools import tool

from app.config import get_settings
from app.ingestion.ocr import ocr_image_bytes, ocr_pdf_page
from app.retrieval.reranker import rerank
from app.retrieval.retriever import retrieve

_SAFE_OPS = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
    ast.Mod: operator.mod,
    ast.USub: operator.neg,
    ast.UAdd: operator.pos,
}


def _safe_eval(node: ast.AST) -> float:
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _SAFE_OPS:
        return _SAFE_OPS[type(node.op)](_safe_eval(node.left), _safe_eval(node.right))
    if isinstance(node, ast.UnaryOp) and type(node.op) in _SAFE_OPS:
        return _SAFE_OPS[type(node.op)](_safe_eval(node.operand))
    raise ValueError("Expression contains unsupported operations")


@tool
def calculator(expression: str) -> str:
    """Evaluate a basic arithmetic expression, e.g. "12 * (3 + 4) / 2". Supports
    + - * / ** % and parentheses only. No variables or function calls."""
    try:
        tree = ast.parse(expression, mode="eval")
        return str(_safe_eval(tree.body))
    except Exception as exc:
        return f"Error evaluating expression: {exc}"


@tool
def retrieve_documents(query: str, doc_id: str | None = None) -> str:
    """Search the ingested documents for passages relevant to `query`. Returns
    the top matching chunks, each prefixed with its chunk_id in brackets so you
    can cite it in your final answer. Use this to ground answers in the user's
    uploaded documents."""
    chunks = rerank(query, retrieve(query, doc_id=doc_id))
    if not chunks:
        return "No relevant chunks found in the ingested documents."
    return "\n\n---\n\n".join(
        f"[{c.chunk_id}] doc_id={c.doc_id} file={c.filename} page={c.page} score={c.score:.3f}\n{c.text}"
        for c in chunks
    )


@tool
def web_search(query: str) -> str:
    """Search the public web for information not contained in the ingested
    documents (e.g. current events, general knowledge). Requires TAVILY_API_KEY
    to be configured; otherwise reports that the tool is unavailable."""
    api_key = get_settings().tavily_api_key
    if not api_key:
        return (
            "web_search is not configured: no TAVILY_API_KEY set. "
            "Answer from the documents or general knowledge instead, and say "
            "that live web search is unavailable."
        )
    from tavily import TavilyClient

    client = TavilyClient(api_key=api_key)
    results = client.search(query=query, max_results=5)
    hits = results.get("results", [])
    if not hits:
        return "No web results found."
    return "\n\n".join(f"{h['title']} ({h['url']}): {h['content']}" for h in hits)


@tool
def ocr_scan(file_path: str, page_number: int = 1) -> str:
    """Run OCR on an image file or a specific page of a PDF at `file_path` on
    the server's filesystem (e.g. a path returned by document ingestion) and
    return the extracted text. Use when the user asks about a scanned document
    that hasn't been ingested yet."""
    try:
        if file_path.lower().endswith(".pdf"):
            return ocr_pdf_page(file_path, page_number) or "No text detected."
        with open(file_path, "rb") as f:
            return ocr_image_bytes(f.read()) or "No text detected."
    except Exception as exc:
        return f"Error running OCR on {file_path}: {exc}"


AGENT_TOOLS = [retrieve_documents, calculator, web_search, ocr_scan]
