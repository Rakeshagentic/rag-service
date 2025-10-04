import pytest
from fastapi.testclient import TestClient
from app.main import app
import base64

client = TestClient(app)

@pytest.fixture
def sample_pdf_base64():
    # Prepare a small dummy PDF base64 string for test
    pdf_content = b"%PDF-1.4\n%âãÏÓ\n1 0 obj\n<< /Type /Catalog /Pages 2 0 R >>\nendobj\n2 0 obj\n<< /Type /Pages /Kids [3 0 R] /Count 1 >>\nendobj\n3 0 obj\n<< /Type /Page /Parent 2 0 R /MediaBox [0 0 200 200] /Contents 4 0 R >>\nendobj\n4 0 obj\n<< /Length 44 >>\nstream\nBT\n/F1 12 Tf\n72 712 Td\n(Hello World) Tj\nET\nendstream\nendobj\nxref\n0 5\n0000000000 65535 f\n0000000010 00000 n\n0000000053 00000 n\n0000000118 00000 n\n0000000207 00000 n\ntrailer\n<< /Size 5 /Root 1 0 R >>\nstartxref\n279\n%%EOF\n"
    return base64.b64encode(pdf_content).decode('utf-8')

def test_upload_pdf_document(sample_pdf_base64):
    payload = {
        "filename": "test_doc.pdf",
        "content": sample_pdf_base64,
        "metadata": {"author": "Test Author"}
    }
    response = client.post("/ingestion/upload", json=payload)
    assert response.status_code == 200
    data = response.json()
    assert data["success"] is True
    assert "document_id" in data
    assert data["filename"] == "test_doc.pdf"
    assert data["chunks_created"] > 0

def test_upload_text_document():
    payload = {
        "filename": "test_text.txt",
        "content": "This is a test text document for ingestion pipeline.",
        "metadata": {"category": "test"},
    }
    response = client.post("/ingestion/upload-text?filename=test_text.txt&text_content=This+is+a+test+text+document+for+ingestion+pipeline.")
    assert response.status_code == 200
    data = response.json()
    assert data["success"] is True
    assert data["filename"] == "test_text.txt"
    assert data["chunks_created"] > 0

def test_invalid_upload_missing_fields():
    # Missing content field
    payload = {
        "filename": "missing_content.pdf"
    }
    response = client.post("/ingestion/upload", json=payload)
    assert response.status_code == 422  # Validation error

def test_get_document_status_unknown_id():
    response = client.get("/ingestion/status/invalid-doc-id")
    assert response.status_code == 404 or response.status_code == 422
