from pydantic import BaseModel, Field
from typing import Optional


class InitUploadRequest(BaseModel):
    team_id: int
    client_id: int
    document_name: str = Field(..., description="Filename to place under team_id/client_id/")
    content_type: Optional[str] = None


class InitUploadResponse(BaseModel):
    bucket: str
    storage_path: str
    signed_url: str
    token: str


class CommitRequest(BaseModel):
    team_id: int
    client_id: int
    storage_path: str
    document_name: Optional[str] = None
    content_type: Optional[str] = None
    sha256: Optional[str] = None


class CommitResponse(BaseModel):
    parent_id: str
    storage_path: str
    sha256: Optional[str] = None


class DeleteResponse(BaseModel):
    deleted: bool
    parent_id: str
    storage_path: Optional[str] = None


class AskRequest(BaseModel):
    team_id: int
    client_id: int
    question: str
    k: int = 4
    max_context_chars: int | None = 8000
    model: str = "gpt-4o-mini"
    temperature: float = 0.0


class AskResponse(BaseModel):
    answer: str
    citations: list[dict]  # [{source, title, doc_id}]
    used_docs: int
