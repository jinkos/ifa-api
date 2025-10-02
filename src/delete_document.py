from fastapi import HTTPException


def resolve_parent_ids_for_path(config, storage_path: str) -> list[str]:
    # Case 1: deterministic ID == storage_path (if you adopted that)
    doc = config.doc_store.mget([storage_path])[0]
    if doc is not None:
        return [storage_path]
    # Case 2: find by metadata.source (works for any id scheme)
    res = config.sb.table("parent_docs").select("id").contains("metadata", {"source": storage_path}).execute()
    return [row["id"] for row in (res.data or [])]

def delete_storage_object(config, storage_path: str) -> None:
    try:
        config.sb.storage.from_(config.STORAGE_BUCKET).remove([storage_path])
    except Exception:
        pass

def purge_ingested(config, parent_ids: list[str]) -> None:
    if not parent_ids:
        return
    # remove parents
    config.doc_store.mdelete(parent_ids)
    # remove children by doc_id metadata
    vs = config.parent_retriever.vectorstore
    for pid in parent_ids:
        try:
            vs.delete(filter={"doc_id": pid})
        except Exception:
            config.sb.table("rag_chunks").delete().contains("metadata", {"doc_id": pid}).execute()

def delete_document(config, storage_path: str) -> str:
    """Delete a document and its associated data from storage and the database.

    Args:
        config: Configuration object containing database and storage clients.
        storage_path (str): The path of the document in storage to be deleted.
    """

    # there may be multiple parent_ids for a given storage_path if re-ingested
    parent_ids = resolve_parent_ids_for_path(config, storage_path)

    # there may be no ingested doc for a given storage_path if upload was never committed
    if not parent_ids:
        delete_storage_object(config, storage_path)
        raise HTTPException(404, detail="No ingested doc found for storage_path")

    # 1) Delete all child chunks for these parent_ids from the vector store by metadata filter
    # 2) Delete parent docs for these parent_ids from the docstore
    # 3) Clear the registry entry for each parent_id
    purge_ingested(config, parent_ids)

    # 4) Delete the storage object itself
    delete_storage_object(config, storage_path)

    # Return the first parent_id for reference
    return parent_ids[0]
