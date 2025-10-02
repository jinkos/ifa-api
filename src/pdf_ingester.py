"""
Supabase-backed replacement for your local PdfReader (Chroma + LocalFileStore) flow.

This version:
- Downloads the uploaded PDF from Supabase Storage (Pattern A path: team_id/client_id/document_name)
- Partitions/sections the PDF with unstructured.partition.pdf (same logic as your original)
- Writes PARENT docs to a Supabase-backed docstore and CHILD chunks to SupabaseVectorStore
- Uses ParentDocumentRetriever so queries return parents (with child-level recall)
- Keeps a per-file registry so re-ingesting the same PDF replaces previous parents/children cleanly

Plug into FastAPI `/docs/commit` when content_type == 'application/pdf'.

Dependencies:
  pip install unstructured[local-inference] pillow
  pip install langchain-core langchain-community langchain-openai langchain-text-splitters

Assumes you already set up (as in your API file):
  - Supabase Client (service role)
  - SupabaseVectorStore bound to table 'rag_chunks' and RPC 'match_documents'
  - SupabaseDocstore (BaseStore[str, Document]) bound to table 'parent_docs'
  - ParentDocumentRetriever(vectorstore, docstore, child_splitter)
"""
from __future__ import annotations

import json
import os
import tempfile
from pathlib import Path
from typing import List
from uuid import uuid4

from supabase import Client
from unstructured.partition.pdf import partition_pdf

from langchain_core.documents import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain.retrievers import ParentDocumentRetriever


class SupabasePdfReader:
    def __init__(
        self,
        sb: Client,
        bucket: str,
        storage_path: str,  # team_id/client_id/document_name
        team_id: int,
        client_id: int,
        parent_retriever: ParentDocumentRetriever,
        child_chunk_size: int = 800,
        child_chunk_overlap: int = 100,
    ) -> None:
        self.sb = sb
        self.bucket = bucket
        self.storage_path = storage_path
        self.team_id = team_id
        self.client_id = client_id
        self.retriever = parent_retriever
        self.splitter = RecursiveCharacterTextSplitter(
            chunk_size=child_chunk_size, chunk_overlap=child_chunk_overlap
        )

        # State filled by extract_sections()
        self.parents: List[dict] = []  # [{id,title,text}]

    # -----------------------
    # Registry helpers (stored in parent docstore)
    # -----------------------
    def _file_id(self) -> str:
        # Use filename portion as a stable id component
        return Path(self.storage_path).name

    def _registry_key(self) -> str:
        # Keep the registry key unique per full storage_path
        return f"__index__:{self.storage_path}"

    def _load_registry(self) -> List[str]:
        doc = self.retriever.docstore.mget([self._registry_key()])[0]
        if doc and doc.page_content:
            try:
                return json.loads(doc.page_content)
            except Exception:
                return []
        return []

    def save_registry(self, parent_ids: List[str]) -> None:
        reg_doc = Document(page_content=json.dumps(parent_ids), metadata={
            "team_id": self.team_id,
            "client_id": self.client_id,
            "source": self.storage_path,
        })
        self.retriever.docstore.mset([(self._registry_key(), reg_doc)])

    def _delete_registry(self) -> None:
        self.retriever.docstore.mdelete([self._registry_key()])

    # -----------------------
    # Storage I/O
    # -----------------------
    def _download_to_tempfile(self) -> str:
        resp = self.sb.storage.from_(self.bucket).download(self.storage_path)
        content: bytes
        if hasattr(resp, "content"):
            content = resp.content  # httpx Response
        elif isinstance(resp, bytes):
            content = resp
        else:
            data = getattr(resp, "data", None)
            if data is None:
                raise RuntimeError("Unexpected download response")
            content = data
        fd, tmp_path = tempfile.mkstemp(suffix=".pdf")
        with os.fdopen(fd, "wb") as f:
            f.write(content)
        return tmp_path

    # -----------------------
    # Extract & ingest
    # -----------------------
    def extract_sections(self, *, hi_res: bool = True) -> None:
        """Partition the PDF and group content by Title -> section (like your original)."""
        tmp_pdf = self._download_to_tempfile()
        try:
            els = partition_pdf(
                filename=tmp_pdf,
                strategy="fast",
                # infer_table_structure=True,
                size={"longest_edge": 2048},
                languages=["eng"],
            )
        finally:
            try:
                os.remove(tmp_pdf)
            except Exception:
                pass

        sections = []
        last = {"title": None, "content": []}
        for e in els:
            cat = getattr(e, "category", "")
            txt = (e.text or "").strip()
            if not txt:
                continue
            if cat == "Title":
                if last["content"]:
                    sections.append(last)
                last = {"title": txt, "content": []}
            else:
                last["content"].append(txt)
        if last["content"]:
            sections.append(last)

        self.parents = []
        for i, s in enumerate(sections):
            self.parents.append({
                "id": f"sec-{i}",
                "title": s["title"] or f"Section {i}",
                "text": "\n".join(s["content"]).strip(),
            })

    def purge_existing(self) -> None:
        prev_parent_ids = self._load_registry()
        if not prev_parent_ids:
            return

        # 1) Remove parents from docstore
        self.retriever.docstore.mdelete(prev_parent_ids)

        # 2) Remove child chunks from vector store by metadata filter
        vec = getattr(self.retriever, "vectorstore", None)
        if vec is not None and hasattr(vec, "delete"):
            # Prefer vectorstore.delete(filter=...) if supported
            for pid in prev_parent_ids:
                try:
                    vec.delete(filter={"doc_id": pid})
                except Exception:
                    # Fallback: direct table deletion on rag_chunks by JSONB contains
                    self.sb.table("rag_chunks").delete().contains("metadata", {"doc_id": pid}).execute()
        else:
            # Fallback if vectorstore object isn’t exposed
            for pid in prev_parent_ids:
                self.sb.table("rag_chunks").delete().contains("metadata", {"doc_id": pid}).execute()

        # 3) Remove registry entry
        self._delete_registry()

    def embed_children(self) -> List[str]:
        """Split to children + embed + store parents/children; returns parent_ids."""
        self.purge_existing()

        file_id = self._file_id()
        parents_with_ids: List[Document] = []
        parent_ids: List[str] = []

        for i, p in enumerate(self.parents):
            doc_id = f"{file_id}::sec::{i}"
            md = {
                "doc_id": doc_id,                   # link key (ParentDocumentRetriever)
                "file_id": file_id,
                "team_id": self.team_id,
                "client_id": self.client_id,
                "source": self.storage_path,
                "title": p["title"],
                "mime": "application/pdf",
            }
            parents_with_ids.append(Document(page_content=p["text"], metadata=md))
            parent_ids.append(doc_id)

        # Add to retriever (splits children using its child_splitter and copies metadata)
        self.retriever.add_documents(parents_with_ids, ids=parent_ids)
        self.save_registry(parent_ids)
        return parent_ids

    def process(self) -> List[str]:
        """Convenience: extract sections then embed. Returns parent_ids."""
        self.extract_sections()
        return self.embed_children()


# -----------------------
# Convenience functions to call from FastAPI /docs/commit
# -----------------------

def ingest_pdf_from_storage(
    sb: Client,
    bucket: str,
    storage_path: str,
    team_id: int,
    client_id: int,
    parent_retriever: ParentDocumentRetriever,
) -> List[str]:
    """Ingest PDF as multiple PARENTS (one per section). Returns list of parent_ids."""
    reader = SupabasePdfReader(
        sb=sb,
        bucket=bucket,
        storage_path=storage_path,
        team_id=team_id,
        client_id=client_id,
        parent_retriever=parent_retriever,
    )
    return reader.process()


def ingest_pdf_single_parent_from_storage(config, payload) -> str:
    """Ingest PDF as a single PARENT doc (fits your CommitResponse with one parent_id)."""
    reader = SupabasePdfReader(
        sb=config.sb,
        bucket=config.STORAGE_BUCKET,
        storage_path=payload.storage_path,
        team_id=payload.team_id,
        client_id=payload.client_id,
        parent_retriever=config.parent_retriever,
    )
    # Extract sections, then join into one big parent
    reader.extract_sections()

    # Purge any previously ingested parents for this storage_path
    reader.purge_existing()

    # Join with headings preserved (explicit newlines)
    lines: list[str] = []
    for p in reader.parents:
        title = p.get("title") or ""
        text = p.get("text", "") or ""
        if title:
            lines.append("# " + title + "\n" + text)
        else:
            lines.append(text)
    full_text = "\n\n".join(lines).strip()

    # Create one parent, retriever will create children via its child_splitter
    parent_id = str(uuid4())
    doc = Document(
        page_content=full_text,
        metadata={
            "doc_id": parent_id,
            "team_id": payload.team_id,
            "client_id": payload.client_id,
            "source": payload.storage_path,
            "title": Path(payload.storage_path).name,
            "mime": "application/pdf",
        },
    )

    config.parent_retriever.add_documents([doc], ids=[parent_id])

    # Save registry so a reingest can delete previous
    reader.save_registry([parent_id])

    return parent_id
