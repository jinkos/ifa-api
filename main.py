from contextlib import asynccontextmanager
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware


@asynccontextmanager
async def lifespan(app: FastAPI):
    # Initialize resources (DB connections, clients, caches) here
    yield
    # Cleanup resources here


app = FastAPI(
    title="ifa-api",
    version="0.1.0",
    description="Stub FastAPI application.",
    lifespan=lifespan,
)

# CORS: permissive for local development; tighten for production
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
    allow_credentials=True,
)


@app.get("/healthz", tags=["health"])  # Kubernetes-style health endpoint
async def healthz():
    return {"status": "ok"}


@app.get("/", tags=["root"])  # Simple welcome endpoint
async def root():
    return {"message": "ifa-api is up"}


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("main:app", host="0.0.0.0", port=8000, reload=True)

