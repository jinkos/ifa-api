from langchain_openai import ChatOpenAI
from langchain_core.prompts import PromptTemplate
from langchain.retrievers import ParentDocumentRetriever  # you already use this

def ask_rag(config, payload):
    """Handle a RAG (Retrieval-Augmented Generation) question by retrieving relevant documents and generating an answer.

    Args:
        config: Configuration object containing database and storage clients.
        payload: An object containing the question, team_id, client_id, and other parameters.
    """

    # Build a new retriever for this call with tenant filter in search_kwargs.
    # (Avoid mutating a global retriever if you handle concurrent requests.)
    _splitter = getattr(config.parent_retriever, "child_splitter", config.child_splitter)
    _vectorstore = config.parent_retriever.vectorstore
    _docstore = config.parent_retriever.docstore

    retr = ParentDocumentRetriever(
        vectorstore=_vectorstore,
        docstore=_docstore,
        child_splitter=_splitter,
        search_kwargs={
            "k": payload.k,
            "filter": {"team_id": payload.team_id, "client_id": payload.client_id},  # ints!
        },
    )

    # Retrieve parents (coherent chunks)
    print("Retrieving for", payload.question)
    print(retr)
    docs = retr.invoke(payload.question) or []
    docs = docs[: payload.k]

    if not docs:
        return "I don't know based on the provided context.", [], 0

    # 3) Build context (trim if needed)
    context_parts = []
    total = 0
    limit = payload.max_context_chars or 10_000
    for d in docs:
        text = d.page_content or ""
        take = text[: max(0, limit - total)]
        if not take:
            break
        context_parts.append(take)
        total += len(take)
        if total >= limit:
            break
    context = "\n\n---\n\n".join(context_parts)

    print(context)

    # 4) Prompt + LLM
    tmpl = PromptTemplate.from_template(
        "Answer the question using only the context. If the answer isn't in the context, say you don't know.\n\n"
        "Question:\n{q}\n\n"
        "Context:\n{c}\n\n"
        "Answer:"
    )
    prompt = tmpl.format(q=payload.question, c=context)

    llm = ChatOpenAI(model=payload.model, temperature=payload.temperature)
    answer = llm.invoke(prompt).content

    # 5) Simple citations from metadata
    cites = []
    seen = set()
    for d in docs:
        md = d.metadata or {}
        key = (md.get("source"), md.get("title"), md.get("doc_id"))
        if key in seen:
            continue
        seen.add(key)
        cites.append({
            "source": md.get("source"),
            "title": md.get("title"),
            "doc_id": md.get("doc_id"),
        })

    print("Answer:", answer)
    print("Cites:", cites)
    print("Used docs:", len(docs))

    return answer, cites, docs
