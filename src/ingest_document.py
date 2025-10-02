from codecs import replace_errors

from fastapi import HTTPException
import mimetypes

from .helpers import download_storage_file, sha256_bytes, get_safe_filename
from .pdf_ingester import ingest_pdf_single_parent_from_storage
from .text_ingester import ingest_text

def _validate_storage_path(payload):

    # Validate path matches tenancy convention
    expected_prefix = f"{payload.team_id}/{payload.client_id}/"
    if not payload.storage_path.startswith(expected_prefix):
        raise HTTPException(status_code=400, detail="storage_path must be team_id/client_id/document_name")

def _get_content_type(payload):

    if payload.content_type:
        return payload.content_type


    guessed = mimetypes.guess_type(get_safe_filename(payload))[0]
    if guessed:
        return guessed

    return "application/octet-stream"

def _verify_sha256(blob, payload):

    # Optional: verify sha256 if provided
    computed_sha = sha256_bytes(blob)
    if payload.sha256 and payload.sha256 != computed_sha:
        raise HTTPException(status_code=400, detail="sha256 mismatch between uploaded file and commit body")

    return computed_sha


def ingest_document(config, payload):

    _validate_storage_path(payload)

    # Fetch object
    blob = download_storage_file(config, payload.storage_path)

    computed_sha = _verify_sha256(blob, payload)

    # get document type
    ctype = _get_content_type(payload)

    # inside /docs/commit after verifying team/client/storage_path:
    if ctype == "application/pdf":
        # NEW: ingest as a single parent (returns one parent_id)
        parent_id = ingest_pdf_single_parent_from_storage(config, payload)
    else:
        parent_id = ingest_text(
            config,
            payload,
            blob,
            ctype,
        )

    return parent_id, computed_sha