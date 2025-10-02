from fastapi import HTTPException
import hashlib


def storage_path_from(team_id: int, client_id: int, filename: str) -> str:
    return f"{team_id}/{client_id}/{filename}"


def sha256_bytes(data: bytes) -> str:
    h = hashlib.sha256()
    h.update(data)
    return h.hexdigest()


def download_storage_file(config, path: str) -> bytes:
    try:
        resp = config.sb.storage.from_(config.STORAGE_BUCKET).download(path)
        if hasattr(resp, "content"):
            return resp.content  # supabase-py may return a Response-like object
        if isinstance(resp, bytes):
            return resp
        # Fallback: try attribute "data"
        data = getattr(resp, "data", None)
        if data is None:
            raise RuntimeError("Unexpected download response type")
        return data
    except Exception as e:
        raise HTTPException(status_code=404, detail=f"Storage object not found at {path}: {e}")


def get_safe_filename(payload):
    name = payload.document_name
    if not name:
        name = payload.storage_path.split("/")[-1]

    return name
