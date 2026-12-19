from pathlib import Path

import pytest
from PIL import Image

from app.agent.tools import (
    calculator,
    ocr_scan,
    reset_scoped_doc_id,
    retrieve_documents,
    set_scoped_doc_id,
)
from app.config import get_settings
from app.mcp_server import calculator_tool, ocr_scan_tool, retrieve_documents_tool


@pytest.fixture
def upload_dir(tmp_path, monkeypatch):
    monkeypatch.setenv("UPLOAD_DIR", str(tmp_path))
    get_settings.cache_clear()
    yield tmp_path
    get_settings.cache_clear()


def test_calculator_valid_expressions():
    assert calculator.invoke({"expression": "2 + 3 * (4 - 1)"}) == "11"
    assert calculator.invoke({"expression": "-5 + 2 ** 3"}) == "3"
    assert calculator.invoke({"expression": "10 % 3"}) == "1"


@pytest.mark.parametrize(
    "expr",
    [
        "",
        "   ",
        "1 / 0",
        "1 % 0",
        "9 ** 9 ** 9",
        "10 ** 101",
        "1000000 ** 100",
        "1000001 ** 2",
        "(-2) ** 0.5",
        "True + 1",
        "__import__('os').system('echo hi')",
        "eval('1+1')",
        "1 + " * 300,
        "1+" * 20 + "1",
        " + ".join(["1"] * 40),
    ],
)
def test_calculator_rejects_unsafe_or_dos_expressions(expr):
    res = calculator.invoke({"expression": expr})
    assert res.startswith("Error evaluating expression:")


def test_ocr_blocks_traversal_and_outside_paths(upload_dir, tmp_path):
    secret = tmp_path.parent / "secret.png"
    Image.new("RGB", (10, 10)).save(secret)

    res_abs = ocr_scan.invoke({"file_path": str(secret)})
    assert "access denied" in res_abs.lower() or "error" in res_abs.lower()

    res_trav = ocr_scan.invoke({"file_path": f"../{secret.name}"})
    assert "access denied" in res_trav.lower() or "error" in res_trav.lower()

    res_invalid_page = ocr_scan.invoke({"file_path": "doc1.pdf", "page_number": 0})
    assert "page_number" in res_invalid_page.lower()


def test_ocr_blocks_symlink_escape(upload_dir, tmp_path, monkeypatch):
    outside = tmp_path.parent / "outside_target.png"
    Image.new("RGB", (10, 10)).save(outside)
    link = upload_dir / "escape.png"
    try:
        link.symlink_to(outside)
    except OSError:
        # Windows without Developer Mode may disallow symlinks; simulate via resolve()
        orig_resolve = Path.resolve

        def fake_resolve(self, strict=False):
            if self.name == "escape.png":
                return outside
            return orig_resolve(self, strict=strict)

        link.write_bytes(b"placeholder")
        monkeypatch.setattr(Path, "resolve", fake_resolve)

    res = ocr_scan.invoke({"file_path": "escape.png"})
    assert "access denied" in res.lower()


def test_ocr_handles_file_vanished_after_validation(upload_dir, monkeypatch):
    img_path = upload_dir / "vanished.png"
    Image.new("RGB", (10, 10)).save(img_path)

    def delete_and_fail(_path):
        img_path.unlink(missing_ok=True)
        raise FileNotFoundError("vanished")

    monkeypatch.setattr("app.agent.tools._read_regular_file_nofollow", delete_and_fail)
    res = ocr_scan.invoke({"file_path": "vanished.png"})
    assert res == "Error running OCR: failed to read document"


def test_ocr_accepts_doc_id_inside_upload_dir(upload_dir, monkeypatch):
    img_path = upload_dir / "doc123.png"
    Image.new("RGB", (20, 20)).save(img_path)
    monkeypatch.setattr("app.agent.tools.ocr_image_bytes", lambda _b: "Detected text")

    res = ocr_scan.invoke({"doc_id": "doc123"})
    assert res == "Detected text"


def test_mcp_tools_enforce_validation_and_ocr_restrictions(upload_dir, tmp_path):
    assert "error" in calculator_tool("").lower()
    assert "non-empty" in retrieve_documents_tool("").lower()
    assert "error" in ocr_scan_tool().lower()
    assert "error" in ocr_scan_tool(doc_id="../etc/passwd").lower()
    outside = tmp_path.parent / "outside.png"
    outside.write_bytes(b"x")
    assert "access denied" in ocr_scan_tool(file_path=str(outside)).lower()


def test_retrieve_documents_respects_scoped_doc_id(monkeypatch):
    captured = {}

    def fake_retrieve(query, doc_id=None):
        captured["doc_id"] = doc_id
        return []

    monkeypatch.setattr("app.agent.tools.retrieve", fake_retrieve)
    monkeypatch.setattr("app.agent.tools.rerank", lambda _q, chunks: chunks)

    token = set_scoped_doc_id("doc-scoped-1")
    try:
        retrieve_documents.invoke({"query": "test"})
    finally:
        reset_scoped_doc_id(token)

    assert captured["doc_id"] == "doc-scoped-1"
