"""Exposes the same tools used by the LangGraph agent (app/agent/tools.py) as
an MCP server, so any MCP client (Claude Desktop, etc.) can call them directly.

Run with: python -m app.mcp_server
"""

try:
    from mcp.server.fastmcp import FastMCP
except ModuleNotFoundError:  # mcp >= 2.0 renamed FastMCP -> MCPServer
    from mcp.server.mcpserver import MCPServer as FastMCP

from app.agent.tools import calculator, ocr_scan, retrieve_documents, web_search

mcp = FastMCP("DocAgent")


@mcp.tool()
def calculator_tool(expression: str) -> str:
    """Evaluate a basic arithmetic expression (+ - * / ** % and parentheses)."""
    if not isinstance(expression, str) or not expression.strip():
        return "Error evaluating expression: expression must be a non-empty string"
    return calculator.invoke({"expression": expression})


@mcp.tool()
def retrieve_documents_tool(query: str, doc_id: str | None = None) -> str:
    """Search the ingested documents in Qdrant for passages relevant to `query`.
    Returns top matching chunks with their chunk_id, doc_id, filename and page."""
    if not isinstance(query, str) or not query.strip():
        return "Query must be a non-empty string."
    return retrieve_documents.invoke({"query": query, "doc_id": doc_id})


@mcp.tool()
def web_search_tool(query: str) -> str:
    """Search the public web via Tavily. Requires TAVILY_API_KEY to be set."""
    if not isinstance(query, str) or not query.strip():
        return "Query must be a non-empty string."
    return web_search.invoke({"query": query})


@mcp.tool()
def ocr_scan_tool(
    doc_id: str | None = None,
    file_path: str | None = None,
    page_number: int = 1,
) -> str:
    """OCR an ingested image or PDF page inside the server's upload directory.
    Prefer `doc_id` over `file_path`."""
    if not doc_id and not file_path:
        return "Error running OCR: either doc_id or file_path must be provided"
    if page_number < 1:
        return "Error running OCR: page_number must be >= 1"
    return ocr_scan.invoke({"doc_id": doc_id, "file_path": file_path, "page_number": page_number})


if __name__ == "__main__":
    mcp.run()
