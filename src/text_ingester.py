from uuid import uuid4
from langchain.schema import Document
from fastapi import HTTPException

from .helpers import get_safe_filename


def extract_text(content: bytes, content_type: str) -> str:
    """Minimal extractor for PoC. Extend with PDF/Docx loaders as needed."""
    if content_type.startswith("text/"):
        try:
            return content.decode("utf-8", errors="ignore")
        except Exception:
            return content.decode("latin-1", errors="ignore")

    # TODO: plug in your PDF/Docx/HTML parsing here (unstructured, pypdf, python-docx, etc.)
    raise HTTPException(
        status_code=415,
        detail=f"Unsupported content-type for PoC extraction: {content_type}. Upload a text/* file or extend extract_text().",
    )

def ingest_parent_text(parent_retriever, team_id: int, client_id: int, text: str, storage_path: str, filename: str,
                       content_type: str) -> str:
    parent_id = str(uuid4())
    parent_doc = Document(
        page_content=text,
        metadata={
            "team_id": team_id,
            "client_id": client_id,
            "source": storage_path,
            "filename": filename,
            "mime": content_type,
            "doc_id": parent_id,  # link key used by ParentDocumentRetriever
        },
    )
    parent_retriever.add_documents([parent_doc], ids=[parent_id])
    return parent_id

def ingest_text(config, payload, blob, ctype):

    # Extract text (extend as needed)
    text = extract_text(blob, ctype)
    print("Extracted", len(text), "text characters")
    # Ingest via ParentDocumentRetriever
    parent_id = ingest_parent_text(
        parent_retriever=config.parent_retriever,
        team_id=payload.team_id,
        client_id=payload.client_id,
        text=text,
        storage_path=payload.storage_path,
        filename=get_safe_filename(payload),
        content_type=ctype,
    )

    return parent_id
