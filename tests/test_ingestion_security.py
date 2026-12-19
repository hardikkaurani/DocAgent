import pytest
from fastapi.testclient import TestClient

from app.config import get_settings
from app.main import app


@pytest.fixture
def upload_client(tmp_path, monkeypatch):
    monkeypatch.setenv("UPLOAD_DIR", str(tmp_path))
    monkeypatch.setenv("MAX_UPLOAD_SIZE_BYTES", "1024")
    monkeypatch.setenv("MAX_PDF_PAGES", "2")
    get_settings.cache_clear()
    yield TestClient(app), tmp_path
    get_settings.cache_clear()


def test_ingest_rejects_unsupported_extension(upload_client):
    client, tmp_path = upload_client
    resp = client.post(
        "/ingest", files={"file": ("malware.exe", b"MZ...", "application/octet-stream")}
    )
    assert resp.status_code == 400
    assert list(tmp_path.iterdir()) == []


def test_ingest_rejects_oversized_file_and_cleans_up(upload_client):
    client, tmp_path = upload_client
    oversized = b"a" * 2048
    resp = client.post("/ingest", files={"file": ("big.txt", oversized, "text/plain")})
    assert resp.status_code == 413
    assert list(tmp_path.iterdir()) == []


def test_ingest_rejects_empty_file(upload_client):
    client, tmp_path = upload_client
    resp = client.post("/ingest", files={"file": ("empty.txt", b"", "text/plain")})
    assert resp.status_code == 400
    assert list(tmp_path.iterdir()) == []


def test_ingest_sanitizes_path_traversal_filename(upload_client, monkeypatch):
    from app.api.routes_ingest import _sanitize_filename

    assert _sanitize_filename("../../etc/passwd\nsecret.txt", "fallback.txt") == "passwd secret.txt"

    client, tmp_path = upload_client
    monkeypatch.setattr(
        "app.api.routes_ingest.embed_texts", lambda texts: [[0.1, 0.2] for _ in texts]
    )
    captured = {}

    def fake_upsert(chunks, vectors, filename):
        captured["filename"] = filename

    monkeypatch.setattr("app.api.routes_ingest.upsert_chunks", fake_upsert)

    resp = client.post(
        "/ingest",
        files={"file": ("../../etc/secret.txt", b"Hello DocAgent!", "text/plain")},
    )
    assert resp.status_code == 200
    body = resp.json()
    assert body["filename"] == "secret.txt"
    assert captured["filename"] == "secret.txt"
    stored_files = list(tmp_path.iterdir())
    assert len(stored_files) == 1
    assert stored_files[0].name == f"{body['doc_id']}.txt"


def test_ingest_rejects_malformed_pdf_and_cleans_up(upload_client):
    client, tmp_path = upload_client
    resp = client.post("/ingest", files={"file": ("bad.pdf", b"not a real pdf", "application/pdf")})
    assert resp.status_code == 400
    assert list(tmp_path.iterdir()) == []


def test_ingest_rejects_corrupted_pdf_with_pdf_header(upload_client):
    client, tmp_path = upload_client
    resp = client.post(
        "/ingest", files={"file": ("corrupt.pdf", b"%PDF-1.4\ngarbage", "application/pdf")}
    )
    assert resp.status_code == 400
    assert list(tmp_path.iterdir()) == []


def test_ingest_rejects_pdf_exceeding_page_limit(upload_client, monkeypatch):
    client, tmp_path = upload_client

    class FakeReader:
        is_encrypted = False

        def __init__(self, _path):
            self.pages = [object(), object(), object()]

    monkeypatch.setattr("app.ingestion.loaders.PdfReader", FakeReader)
    resp = client.post("/ingest", files={"file": ("many.pdf", b"%PDF-1.4\n%", "application/pdf")})
    assert resp.status_code == 400
    assert "page count" in resp.json()["detail"].lower()
    assert list(tmp_path.iterdir()) == []


def test_ingest_rejects_malformed_image_and_cleans_up(upload_client):
    client, tmp_path = upload_client
    resp = client.post("/ingest", files={"file": ("fake.png", b"not an image", "image/png")})
    assert resp.status_code == 400
    assert list(tmp_path.iterdir()) == []


def test_ingest_rejects_binary_disguised_as_txt(upload_client):
    client, tmp_path = upload_client
    resp = client.post(
        "/ingest", files={"file": ("binary.txt", b"\x89PNG\r\n\x1a\n\x00\x01", "text/plain")}
    )
    assert resp.status_code == 400
    assert list(tmp_path.iterdir()) == []


def test_ingest_handles_empty_whitespace_document_without_upserting(upload_client, monkeypatch):
    client, _ = upload_client
    called = False

    def fail_if_called(*_args, **_kwargs):
        nonlocal called
        called = True

    monkeypatch.setattr("app.api.routes_ingest.embed_texts", fail_if_called)
    monkeypatch.setattr("app.api.routes_ingest.upsert_chunks", fail_if_called)

    resp = client.post("/ingest", files={"file": ("blank.txt", b"   \n\t  ", "text/plain")})
    assert resp.status_code == 200
    assert resp.json()["num_chunks"] == 0
    assert called is False


def test_ingest_cleans_up_file_on_embedding_failure(upload_client, monkeypatch):
    client, tmp_path = upload_client

    def boom(_texts):
        raise RuntimeError("/secret/internal/path/boom")

    monkeypatch.setattr("app.api.routes_ingest.embed_texts", boom)
    resp = client.post("/ingest", files={"file": ("doc.txt", b"Valid text content.", "text/plain")})
    assert resp.status_code == 500
    assert "/secret/internal/path" not in resp.text
    assert list(tmp_path.iterdir()) == []


def test_ingest_cleans_up_file_on_qdrant_upsert_failure(upload_client, monkeypatch):
    client, tmp_path = upload_client
    monkeypatch.setattr(
        "app.api.routes_ingest.embed_texts", lambda texts: [[0.1, 0.2] for _ in texts]
    )

    def boom_upsert(*_args, **_kwargs):
        raise RuntimeError("qdrant unavailable")

    monkeypatch.setattr("app.api.routes_ingest.upsert_chunks", boom_upsert)
    resp = client.post("/ingest", files={"file": ("doc.txt", b"Valid text content.", "text/plain")})
    assert resp.status_code == 500
    assert list(tmp_path.iterdir()) == []


def test_ingest_rejects_oversized_image_dimensions(upload_client, monkeypatch):
    from io import BytesIO

    from PIL import Image

    client, tmp_path = upload_client
    monkeypatch.setenv("MAX_IMAGE_PIXELS", "100")
    get_settings.cache_clear()

    buf = BytesIO()
    Image.new("RGB", (20, 20)).save(buf, format="PNG")  # 400 pixels > 100
    resp = client.post("/ingest", files={"file": ("big.png", buf.getvalue(), "image/png")})
    assert resp.status_code == 400
    assert list(tmp_path.iterdir()) == []
