"""Exposes the same tools used by the LangGraph agent (app/agent/tools.py) as
an MCP server, so any MCP client (Claude Desktop, etc.) can call them directly.

Run with: python -m app.mcp_server
"""

from mcp.server.fastmcp import FastMCP

from app.agent.tools import calculator, ocr_scan, retrieve_documents, web_search

mcp = FastMCP("DocAgent")


@mcp.tool()
def calculator_tool(expression: str) -> str:
    """Evaluate a basic arithmetic expression (+ - * / ** % and parentheses)."""
    return calculator.invoke({"expression": expression})


@mcp.tool()
def retrieve_documents_tool(query: str, doc_id: str | None = None) -> str:
    """Search the ingested documents in Qdrant for passages relevant to `query`.
    Returns top matching chunks with their chunk_id, doc_id, filename and page."""
    return retrieve_documents.invoke({"query": query, "doc_id": doc_id})


@mcp.tool()
def web_search_tool(query: str) -> str:
    """Search the public web via Tavily. Requires TAVILY_API_KEY to be set."""
    return web_search.invoke({"query": query})


@mcp.tool()
def ocr_scan_tool(file_path: str, page_number: int = 1) -> str:
    """OCR an image or a specific PDF page at `file_path` on the server."""
    return ocr_scan.invoke({"file_path": file_path, "page_number": page_number})


if __name__ == "__main__":
    mcp.run()
