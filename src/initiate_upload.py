from .pydantic_api_models import *
from fastapi import HTTPException


def check_file_exists(config, payload: InitUploadRequest) -> bool:

    # Reject overwrites by checking if the object exists first and returning 409.
    existing = config.sb.storage.from_(config.STORAGE_BUCKET).list(f"{payload.team_id}/{payload.client_id}/", {"search": payload.document_name, "limit": 1})
    if existing and len(existing) > 0:
        raise HTTPException(status_code=409, detail="File already exists at storage_path; choose a different document_name or delete first.")
    # For PoC we let Storage enforce uniqueness based on signed URL tokens.


def generate_signed_url_and_token(config, payload: InitUploadRequest, storage_path: str):

    try:
        # create_signed_upload_url returns { signedUrl, token }
        res = config.sb.storage.from_(config.STORAGE_BUCKET).create_signed_upload_url(storage_path)
        signed_url = res.get("signedUrl") if isinstance(res, dict) else getattr(res, "signed_url", None)
        token = res.get("token") if isinstance(res, dict) else getattr(res, "token", None)
        if not signed_url or not token:
            raise RuntimeError("create_signed_upload_url did not return signedUrl/token")
    except Exception as e:
        raise HTTPException(status_code=500, detail=f"Failed to create signed upload URL: {e}")

    return signed_url, token


def initiate_upload(config, payload: InitUploadRequest, storage_path: str):

    check_file_exists(config, payload)

    signed_url, token = generate_signed_url_and_token(config, payload, storage_path)

    return signed_url, token
