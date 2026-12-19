"""Agent tools: retrieval (primary grounding tool), calculator, web search
(Tavily), and on-demand OCR. Defined once here and used both by the LangGraph
agent (agent/graph.py) and re-exposed to external MCP clients (mcp_server.py)."""

import ast
import contextvars
import math
import operator
import os
import re
import stat
from collections.abc import Callable
from pathlib import Path

from langchain_core.tools import tool

from app.config import get_settings
from app.ingestion.loaders import IMAGE_EXTENSIONS
from app.ingestion.ocr import ocr_image_bytes, ocr_pdf_page
from app.retrieval.reranker import rerank
from app.retrieval.retriever import retrieve

_SCOPED_DOC_ID: contextvars.ContextVar[str | None] = contextvars.ContextVar(
    "scoped_doc_id", default=None
)

_BIN_OPS: dict[type[ast.operator], Callable[[float, float], float]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
    ast.Mod: operator.mod,
}
_UNARY_OPS: dict[type[ast.unaryop], Callable[[float], float]] = {
    ast.USub: operator.neg,
    ast.UAdd: operator.pos,
}

_MAX_EXPR_LENGTH = 512
_MAX_AST_NODES = 64
_MAX_AST_DEPTH = 16
_MAX_ABS_VALUE = 1e100
_MAX_POW_BASE = 1e6
_MAX_POW_EXP = 100

_SAFE_DOC_ID_RE = re.compile(r"^[A-Za-z0-9_-]{1,128}$")
_OCR_ALLOWED_SUFFIXES = IMAGE_EXTENSIONS | {".pdf"}


def set_scoped_doc_id(doc_id: str | None) -> contextvars.Token[str | None]:
    return _SCOPED_DOC_ID.set(doc_id)


def reset_scoped_doc_id(token: contextvars.Token[str | None]) -> None:
    _SCOPED_DOC_ID.reset(token)


def _count_ast_nodes(node: ast.AST) -> int:
    return 1 + sum(_count_ast_nodes(child) for child in ast.iter_child_nodes(node))


def _check_finite_number(val: float) -> float:
    if isinstance(val, (bool, complex)) or not isinstance(val, (int, float)):
        raise TypeError("Expression contains unsupported operand type")
    fval = float(val)
    if not math.isfinite(fval) or abs(fval) > _MAX_ABS_VALUE:
        raise ValueError("Numeric result out of allowed range")
    return val


def _safe_eval(node: ast.AST, depth: int = 0) -> float:
    if depth > _MAX_AST_DEPTH:
        raise ValueError("Expression exceeds maximum nesting depth")

    if isinstance(node, ast.Constant):
        if isinstance(node.value, bool) or not isinstance(node.value, (int, float)):
            raise TypeError("Expression contains unsupported constant")
        return _check_finite_number(node.value)

    if isinstance(node, ast.BinOp) and type(node.op) in _BIN_OPS:
        left = _safe_eval(node.left, depth + 1)
        right = _safe_eval(node.right, depth + 1)

        if isinstance(node.op, ast.Pow):
            if abs(right) > _MAX_POW_EXP or abs(left) > _MAX_POW_BASE:
                raise ValueError("Exponentiation operands exceed allowed limits")
            if left < 0 and not float(right).is_integer():
                raise ValueError("Negative base with fractional exponent is not supported")

        if isinstance(node.op, (ast.Div, ast.Mod)) and right == 0:
            raise ValueError("Division by zero")

        result = _BIN_OPS[type(node.op)](left, right)
        return _check_finite_number(result)

    if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY_OPS:
        operand = _safe_eval(node.operand, depth + 1)
        return _check_finite_number(_UNARY_OPS[type(node.op)](operand))

    raise ValueError("Expression contains unsupported operations")


@tool
def calculator(expression: str) -> str:
    """Evaluate a basic arithmetic expression, e.g. "12 * (3 + 4) / 2". Supports
    + - * / ** % and parentheses only. No variables or function calls."""
    if not isinstance(expression, str) or not expression.strip():
        return "Error evaluating expression: empty expression"
    if len(expression) > _MAX_EXPR_LENGTH:
        return f"Error evaluating expression: exceeds max length of {_MAX_EXPR_LENGTH} characters"
    try:
        tree = ast.parse(expression.strip(), mode="eval")
        if _count_ast_nodes(tree) > _MAX_AST_NODES:
            return (
                f"Error evaluating expression: exceeds max AST complexity of {_MAX_AST_NODES} nodes"
            )
        return str(_safe_eval(tree.body))
    except (SyntaxError, TypeError, ValueError, ArithmeticError, OverflowError) as exc:
        return f"Error evaluating expression: {exc}"


@tool
def retrieve_documents(query: str, doc_id: str | None = None) -> str:
    """Search the ingested documents for passages relevant to `query`. Returns
    the top matching chunks, each prefixed with its chunk_id in brackets so you
    can cite it in your final answer. Use this to ground answers in the user's
    uploaded documents."""
    if not isinstance(query, str) or not query.strip():
        return "Query must be a non-empty string."
    effective_doc_id = _SCOPED_DOC_ID.get() or doc_id
    chunks = rerank(query, retrieve(query, doc_id=effective_doc_id))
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
    if not isinstance(query, str) or not query.strip():
        return "Query must be a non-empty string."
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


def _resolve_upload_target(doc_id: str | None = None, file_path: str | None = None) -> Path:
    """Resolve an OCR target strictly inside the configured upload_dir."""
    upload_dir = Path(get_settings().upload_dir).resolve()

    if doc_id:
        if not _SAFE_DOC_ID_RE.match(doc_id):
            raise ValueError("Invalid document identifier")
        matches = [
            p
            for p in upload_dir.glob(f"{doc_id}.*")
            if p.suffix.lower() in _OCR_ALLOWED_SUFFIXES and p.is_file()
        ]
        if not matches:
            raise ValueError("Document not found in upload directory")
        candidate = matches[0]
    elif file_path:
        raw_path = Path(file_path)
        candidate = raw_path if raw_path.is_absolute() else (upload_dir / raw_path)
    else:
        raise ValueError("Either doc_id or file_path must be provided")

    try:
        resolved = candidate.resolve(strict=True)
    except OSError as exc:
        raise ValueError("File not found in upload directory") from exc

    if not resolved.is_relative_to(upload_dir) or not resolved.is_file():
        raise ValueError("Access denied: path must reside inside the upload directory")

    if resolved.suffix.lower() not in _OCR_ALLOWED_SUFFIXES:
        raise ValueError("Unsupported file type for OCR")

    return resolved


def _read_regular_file_nofollow(path: Path) -> bytes:
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0)
    fd = os.open(path, flags)
    try:
        st = os.fstat(fd)
        if not stat.S_ISREG(st.st_mode):
            raise ValueError("Access denied: target is not a regular file")
        with os.fdopen(fd, "rb") as f:
            fd = -1
            return f.read()
    finally:
        if fd != -1:
            os.close(fd)


@tool
def ocr_scan(
    file_path: str | None = None,
    page_number: int = 1,
    doc_id: str | None = None,
) -> str:
    """Run OCR on an ingested image or PDF page inside the upload directory.
    Prefer passing `doc_id` (returned by ingestion); `file_path` is also
    restricted to the upload directory."""
    settings = get_settings()
    if page_number < 1 or page_number > settings.max_pdf_pages:
        return f"Error running OCR: page_number must be between 1 and {settings.max_pdf_pages}"
    try:
        target = _resolve_upload_target(doc_id=doc_id, file_path=file_path)
        if target.suffix.lower() == ".pdf":
            return ocr_pdf_page(str(target), page_number) or "No text detected."
        return ocr_image_bytes(_read_regular_file_nofollow(target)) or "No text detected."
    except ValueError as exc:
        return f"Error running OCR: {exc}"
    except OSError:
        return "Error running OCR: failed to read document"


AGENT_TOOLS = [retrieve_documents, calculator, web_search, ocr_scan]
