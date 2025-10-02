from supabase import create_client, Client
from langchain.schema import Document
from langchain_core.stores import BaseStore

class SupabaseDocstore(BaseStore[str, Document]):
    """A simple key-value document store using Supabase as the backend.
    Assumes a table with at least columns: id (text, primary key), content (text), metadata (jsonb).
    """

    def __init__(self, sb_client: Client, table: str = "parent_docs"):
        # enough data for accessing the table
        self.sb = sb_client
        self.table = table

    def mget(self, keys: list[str]) -> list[Document | None]:
        if not keys:
            return []

        res = self.sb.table(self.table).select("*").in_("id", keys).execute()
        rows = {r["id"]: r for r in (res.data or [])}
        out = []
        for k in keys:
            r = rows.get(k)
            if r:
                out.append(Document(page_content=r["content"], metadata=r["metadata"]))
            else:
                out.append(None)
        return out

    def mset(self, items: list[tuple[str, Document]]) -> None:
        payload = [
            {
                "id": k,
                "client_id": d.metadata.get("client_id"),
                "content": d.page_content,
                "metadata": d.metadata,
            }
            for k, d in items
        ]
        if payload:
            self.sb.table(self.table).upsert(payload, on_conflict="id").execute()

    def mdelete(self, keys: list[str]) -> None:
        if keys:
            self.sb.table(self.table).delete().in_("id", keys).execute()

    def yield_keys(self, prefix: str | None = None):
        q = self.sb.table(self.table).select("id")
        if prefix:
            q = q.like("id", f"{prefix}%")
        res = q.execute()
        for row in (res.data or []):
            yield row["id"]
