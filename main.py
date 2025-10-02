from contextlib import asynccontextmanager
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi import Body, Query

from supabase import create_client, Client

from langchain_openai import OpenAIEmbeddings
from langchain_community.vectorstores import SupabaseVectorStore
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain.retrievers import ParentDocumentRetriever

from src.supabase_docstore import SupabaseDocstore
from src.helpers import storage_path_from
from src.pydantic_api_models import *
import config
from src.delete_document import delete_document
from src.initiate_upload import initiate_upload
from src.ingest_document import ingest_document
from src.ask_rag import ask_rag


@asynccontextmanager
async def lifespan(app: FastAPI):
    yield
    # Cleanup resources here


app = FastAPI(
    title="ifa-api",
    version="0.1.0",
    description="Stub FastAPI application.",
    lifespan=lifespan,
)

ALLOWED_ORIGINS = [
    "http://localhost:3000/dashboard/documents",
    "https://ifa-web-nine.vercel.app",
    "https://ifa-web-nine.vercel.app/dashboard/documents"
]

# CORS: permissive for local development; tighten for production
app.add_middleware(
    CORSMiddleware,
    allow_origins=ALLOWED_ORIGINS,
    allow_methods=["*"],
    allow_headers=["*"],
    allow_credentials=True,
)

# Supabase client (service role)
sb: Client = create_client(config.SUPABASE_URL, config.SUPABASE_SERVICE_KEY)

### ---------------------
# Supabase + Vector Store + Retriever setup
### ---------------------

# Embeddings & vector store
embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
vectorstore = SupabaseVectorStore(
    client=sb,
    embedding=embeddings,
    table_name="rag_chunks",
    query_name="w_match_documents",  # Your SQL RPC must exist and honor metadata filter
)

doc_store = SupabaseDocstore(sb, table="parent_docs")

# ParentDocumentRetriever setup
# child_splitter = RecursiveCharacterTextSplitter(chunk_size=1000, chunk_overlap=200)
child_splitter = RecursiveCharacterTextSplitter(chunk_size=800, chunk_overlap=100)
parent_retriever = ParentDocumentRetriever(
    vectorstore=vectorstore,
    docstore=doc_store,
    child_splitter=child_splitter,
)

config.embeddings = embeddings
config.parent_retriever = parent_retriever
config.doc_store = doc_store
config.sb = sb
config.vectorstore = vectorstore
config.child_splitter = child_splitter


@app.post("/uploads/init", response_model=InitUploadResponse)
def init_upload(
        request: Request,
        payload: InitUploadRequest = Body(...)
):
    """
    1) Generate a signed upload URL (and token) for the path team_id/client_id/document_name.
    2) Frontend uploads directly using supabase-js: `uploadToSignedUrl(path, token, file)`
    """
    storage_path = f"{payload.team_id}/{payload.client_id}/{payload.document_name}"

    signed_url, token = initiate_upload(config, payload, storage_path)

    return InitUploadResponse(
        bucket=config.STORAGE_BUCKET,
        storage_path=storage_path,
        signed_url=signed_url,
        token=token,
    )


@app.post("/docs/commit", response_model=CommitResponse)
def commit_ingest(
        request: Request,
        payload: CommitRequest = Body(...)
):
    """
    After the frontend uploads to `storage_path`, call this to ingest into RAG.
    We download the object, extract text, split+embed via ParentDocumentRetriever, and store parent+children.
    """
    parent_id, computed_sha = ingest_document(config, payload)

    return CommitResponse(parent_id=parent_id, storage_path=payload.storage_path, sha256=computed_sha)


@app.delete("/docs/by-path", response_model=DeleteResponse)
def delete_document_by_path(
        request: Request,
        team_id: int = Query(...),
        client_id: int = Query(...),
        filename: str = Query(...),
):
    storage_path = storage_path_from(team_id, client_id, filename)
    parent_id = delete_document(config, storage_path)
    return DeleteResponse(deleted=True, parent_id=parent_id, storage_path=storage_path)


@app.post("/rag/ask", response_model=AskResponse)
def rag_ask(
        request: Request,
        payload: AskRequest = Body(...)
):
    answer, cites, docs = ask_rag(config, payload)

    return AskResponse(answer=answer, citations=cites, used_docs=len(docs))


@app.get("/health", tags=["health"])  # Kubernetes-style health endpoint
async def health():
    return {"status": "ok"}


@app.get("/", tags=["root"])  # Simple welcome endpoint
async def root():
    return {"message": "ifa-api is up"}

# if __name__ == "__main__":
#     import uvicorn
#
#     uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)
